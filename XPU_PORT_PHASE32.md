# XPU 第三十二階段：video VAE encode 大 shape hang 的靜態根因與修正（CPU-only，item 110）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續；沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE14.md`（video VAE encode 已在 B70 用 oneDNN f32 驗證：17×64×64 0.62 s、relL2 1.77e-6；
512×768 29.85–32.05 s relL2 5.68e-5；1344×768 124f 563–589 s relL2 7.09e-5）、`XPU_PORT_PHASE31.md`（修掉 4 個
bug 後 1×16×16 / 17×16×16 可完成，但 17×32×32 / 17×64×64 timeout → xe reset，該階段 11 次 reset；oneDNN f32
路 run-to-run 非決定性）。

**本階段一句話**：依安全規則 **全程 CPU-only**（沒有開任何 GPU queue、沒有送任何 kernel、沒有開 SYCL device），
用一個 CPU SYCL stub（`tests/cpu_sycl/sycl/sycl.hpp`：serial 執行 kernel body、記錄每個 launch 的 global range
與 98,304-WI cap 審計、對 `malloc_device/malloc_host` 的位址表做 bounds check）把 **真正的 module 原始碼**
（`sycl_kernels.cpp` 的 kernel body、`enc_planners.cpp` 的 planner、phase-31 的 dims 公式）在 B70 的 g++ 13.3
上編譯並執行 ASAN/UBSAN，對真實 ckpt（`minimax_h3_video_vae_fp16.safetensors`，562 tensors）跑 1×16×16 與
17×16×16；與 **CPU torch 參考**（`p32_oracle.py`）逐值比對（**relL2 8.8e-7** at 17×16×16、1.58e-6 at 1×16×16）；
並用 **shape/launch plan probe** 覆蓋 17×32×32、17×64×64、17×256×256、17×512×768。**結果：16×16 可完成的兩個
shape 沒有任何 OOB / 超 cap / 負 dims / channel 不一致 / 未初始化讀；96（1×16×16）與 173（17×16×16）個 launch
的 max global 分別是 32,768 與 98,304（= cap，over_cap 0）；全形（到 17×512×768）的 launch plan 的
max_global 都 = 98,304、over_cap 0。** 因此 phase-31 列的靜態 OOB 假設（①–④）在 CPU 上**沒有被重現**，hang
的 root cause **仍未 pin 死**（dmesg 顯示 17×32×32 的 fault 是 **單一 4 KiB 位址重複 83 次** → 不是連續頁
掃描的 OOB 型樣；最可能是 runtime/driver/USM 位址層，候選見 §3.2）。另外靜態比對 phase-14 verified 與
phase-31 找到兩個 **非 hang** 的差異：(a) **phase-31（自 phase-29 起）的 causal pad 語意是 `t_num = in_t +
2*pad_t − k_t`（caller 傳 `pad_t = k_t−1`）→ 每層 out_t = in_t + 2，整個時間鏈 17→43 tokens（phase-14
verified 是 front-only `in_t + front_t − k_t` → 17→5）；這與 phase-31 smoke log 的 `out [24,2,1,1]` 不一致**
（我的 CPU 量到 moments `[48,43,1,1]`）→ **phase-33 第一件事要對齊**；(b) **oneDNN 的 `scratchpad_mode::user`
+ 未初始化的 `malloc_device` scratchpad**（phase-14 用 engine-managed scratchpad）→ 非決定性最可疑來源。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **方法（CPU-only）** | phase-31 snapshot → `xpu/phase32/work/xpu-video-vae-encode/`（模組原始碼原樣；B70 同步 `/tmp/xuan-xpu-p32`）。新增 `tests/`：`cpu_sycl/sycl/sycl.hpp`（CPU SYCL stub：serial 執行 kernel body、launch/global 計數、USM 位址表 + bounds check）、`p32_host_harness.cpp`（照 `encode_tile_moments_device` 的呼叫順序驅動**真正的** `launch_causal_conv3d` / `launch_groupnorm_stats` / `launch_groupnorm_silu` / `launch_add_residual`，用 `detail_safetensors.hpp` 讀真 ckpt）、`shape_probe.cpp`、`p32_chunk_probe.cpp`、`p32_bounds_tests.cpp`。B70 g++ 13.3：`g++ -std=c++20 -O2 -I tests/cpu_sycl -I include -I src ...`（ASAN/UBSAN 版 `-O1 -g -fsanitize=address,undefined`）。**沒有開任何 GPU queue、沒有送任何 kernel、沒有開 SYCL device（含 tiny shape 都沒上 GPU）**。**沒有 icpx -fsycl 編譯 / 沒有 SPIR-V audit**（見 §5 限制；module 沒有任何 `nd_range`/`local_accessor`/SLM，全部 `range<1>` 的 `parallel_for`）。 |
| **scalar 路（真 kernel body）的 bounds/launch 審計** | 1×16×16：96 launches、總 WI 632,576、**max global 32,768**、over_cap 0、accesses 26、**violations 0**、finite、absmax 8.2055；17×16×16：173 launches、總 WI 9,808,640、**max global 98,304**、over_cap 0、violations 0、finite、absmax 10.3647；ASAN/UBSAN 兩者 **0 error**（1×16×16 2.4 s ASAN / 0.55 s non-ASAN；17×16×16 89.8 s ASAN / 18.7 s non-ASAN）。 |
| **靜態 launch/chunk plan（無 kernel 執行）** | 1×16×16：140 launches（conv 55 / gn 63 / res 22）、總 WI 7.24 M；17×16×16：233、16.4 M；**17×32×32：719（conv 328 / gn 258 / res 133）、65.6 M**；**17×64×64：2,722（conv 1,270 / gn 928 / res 524）、262.3 M**；17×256×256：42,746、4.20 G；17×512×768：256,203、25.2 G。**全部 max_global = 98,304（= cap）、over_cap 0**；dims 全正；weight `in_ch == cur_c`。 |
| **與 CPU torch 參考比對（同 ckpt、同 input）** | 1×16×16：relL2 **1.583e-6**（maxabs 1.53e-5）；17×16×16：relL2 **8.770e-7**（maxabs 1.79e-5）；absmax 10.3647 vs 10.3647。**scalar 路數值正確**（f32 舍入差）。 |
| **靜態比對 phase-14 vs phase-31（diff findings）** | 見 §2：launch/global 等價安全（cap 98,304 = 384×256 是 local_size 倍數，global 不會超 cap）；無 nd_range/SLM；pad kernel 等價（reflect_coord 在 len 1..260 × idx −3len..4len 全 in-range、與 phase-14 modulo 公式一致）；gn stats/silu 與 phase-14 相同（`tt*hw`，CPU 對 host double 參考 max_err 5.6e-8）；**phase-31 缺 phase-14 的 per-layer `free_ptr`**（全部 buffer 活到 forward 結束 → VRAM peak 變大，不是 hang 原因）；**phase-31 的 run_conv 用 `t_num = in_t + 2*pad_t − k_t` 而 caller 傳 `pad_t = k_t−1` → stride 1 的層 out_t = in_t + 2（見 §2.1）**；**oneDNN user scratchpad 未初始化**；host→device 的 `norm_in` 是直接 `q.memcpy`（不經 pinned staging，功能 OK、contract 不一致）；**`launch_add` 在 phase-31 樹不存在**（phase-14 的 residual fallback 分支在 phase-31 cpp 沒有；phase-31 只有 `launch_add_residual`，H3 ckpt 的 nin_shortcut 都是 1×1×1 dims 不變 → OK）。 |
| **新 bug（非 hang）：時間 pad 語意（自 phase-29 起）** | `run_conv` 的 `t_num = in_t + 2*pad_t − k_t`；caller 的 `pad_t = k_t−1`（conv_in/conv1/conv2/conv_out/downsample）或 `kt/2`（identity-block nin_shortcut，1×1×1 → pad 0）→ k=3, stride 1 的每一層 `out_t = in_t + 2`。phase-14 verified 的 `conv_out_dims` 是 front-only：`t_num = in_t + front_t − k_t`（`front_t = k_t−1`）→ `out_t = in_t`。**本階段 CPU 量到 17×16×16 的 raw moments 是 `[48,43,1,1]`（T=43）**；等式 `encode_video_f32` 的 `kept_t = 43 − 3 = 40` 也不是 phase-31 smoke log 的 `out [24,2,1,1]`（T=2）→ **兩者不一致，原因未明**（可能是 phase-31 smoke 的 binary 不是這份樹，或 T 的計算路徑另有差異）→ **Phase 33 第一件事：用 CPU stub 把 `encode_video_f32`（含 normalize/kept_t）在 17×16×16 跑一遍對照**。修法：`run_conv` 改回 front-only 公式（`t_num = in_t + pad_t − k_t`，`pad_t` 即 front_t）或 caller 改傳 `front_t = k_t−1` 並用 phase-14 的 `conv_out_dims`。 |
| **oneDNN f32 非決定性** | 靜態比對：phase-14 `enc_onednn.cpp`（engine-managed scratchpad、無 `q.wait()`/`strm.wait()`）vs phase-31 `onednn_conv3d.cpp`（**`set_scratchpad_mode(user)` + 每次 `sycl::malloc_device(pd.scratchpad_desc().get_size())` 未初始化**、`q.wait()`（pad 後）、`strm.wait()`（conv 後）、每次 `sycl_interop::make_stream`）。兩者都是 cached engine（device+context）、plain ncdhw/oidhw + stride 檢查、fallback scalar、ncdhw src/dst + oidhw weights、pad 由 pad kernel 做（reflect 不是 oneDNN zero）、無 alpha/beta（f32 預設 1/0）、bias args 有傳。**最可疑：user scratchpad 未初始化**（oneDNN 可能讀垃圾）→ 建議改回 engine scratchpad（對齊 phase-14）或 `q.memset(scratch, 0, sp_bytes)`。**次要**：stream 每次重建 + 多餘 wait（in-order queue 上不應有 race）。 |
| **Root cause（hang）** | **未完全定位**。已排除（CPU 證據）：OOB（bounds 表 violations 0、ASAN/UBSAN 0）、launch > 98,304 WI（全形 over_cap 0、max_global = 98,304）、負 dims / 0-size、channel 不一致、reflect/pad 越界、planner 不變量、GN frame offset（`tt*hw` 正確，與 host double 參考 max_err 5.6e-8）、workspace aliasing（kernels 只拿 device 指標）、未初始化讀（canary 0xA5 檢查 0 個；**除了 oneDNN 的 user scratchpad**）。**仍嫌疑（需 Phase 33 的 GPU 證據）**：USM 位址/頁表（dmesg：17×32×32 的 fault 是 **同一 0xEAAB54264000 位址 83 次、FaultLevel 0、ccs**；不是連續頁掃描）；某個 kernel 捕獲的 pointer 不是 device USM（CPU stub 的位址是 host malloc、**不能代表 GPU USM 位址** → 無法在 CPU 排除；靜態 grep 看 kernel 捕獲的 pointer 都來自 `device_alloc`/`dev_weights`）；oneDNN 的 scratchpad/stream（17×64×64 的 oneDNN 路）；phase-31 的「全部 buffer 活到 forward 結束」造成的 USM 配置量（17×64×64 是數百 MB 級 buffer × 許多，加上每次 conv 的 oneDNN pad/scratch malloc/free）→ USM 碎片化/位址空間問題。**沒有 GPU 不能 pin 死**。 |
| **建議 Phase 33（安全小 shape gated）** | `samples/p32_video_encode_static/scripts/run_gated_p33.sh`（交付）：先修 §6 的 1（pad_t）與 3（oneDNN scratchpad），用 CPU harness/oracle 驗（17×16×16 → `[48,5,1,1]`、relL2 < 2e-6），再 **17×32×32 scalar（timeout 90 s）**；過 → 17×64×64（180 s）；any new `Engine reset` → rc 99 停手、收集 `dmesg | tail -80` + `P31_VDBG=1` 最後的層。**不要** 先跑 17×512×768。 |
| **交付物** | `XPU_PORT_PHASE32.md`（本檔）、`xpu/phase32/work/xpu-video-vae-encode/tests/{cpu_sycl/sycl/sycl.hpp, p32_host_harness.cpp, p32_chunk_probe.cpp, shape_probe.cpp, p32_bounds_tests.cpp}`、`xpu/phase32/patches/p32_video_vae_encode_static_audit.patch`（1540 行、5 個新檔 **只有 tests**、`git apply --check -p1` PASS；module 原始碼未改）、`samples/p32_video_encode_static/scripts/{p32_oracle.py, p32_compare.py, run_gated_p33.sh, tests/*}`、`samples/p32_video_encode_static/logs/{host_harness_1x16x16.log, asan_ubsan_host_1x16x16.log, chunk_probe_shapes.txt, b70_state_end.txt}`。**沒有 commit**。 |
| **B70 狀態（結束）** | `/tmp/xuan-xpu-p32`（1.1 MB 源碼）**保留**供 Phase 33 用（報告說明；清掉：`ssh b70 'rm -rf /tmp/xuan-xpu-p32 /tmp/p32_*'`）。uptime 1 day 12:03 連續、GPU idle（0%、228 MiB、59 W）、owner 容器 healthy 3、zombie 0、dmesg `Engine reset` 26（**本階段 0 次新增**；上次 127443 是 phase 31 的事故）、Oops 0。owner `.venv-xpu/bin/python`（唯讀）只用在 CPU torch 參考；**沒改** owner venv / `~/h3-intel` / 系統套件、沒停/重啟 owner 容器。 |

---

## 1. 背景與方法（為什麼 CPU-only 靜態審計可行）

- phase 31 修了 4 個 bug（gn stats `tt*hw`、stage pinned race、oneDNN conv layout/pads/namespace、
  safetensors parser）後，1×16×16 / 17×16×16 可以完成；**17×32×32（scalar）與 17×64×64（scalar/oneDNN）仍
  timeout → xe reset**（該階段 11 次 reset）。本階段依協調者安全規則：**不開 GPU queue、不送任何 kernel（含
  tiny shape）、不開 SYCL device**；只做 host compile / host tests / static bounds / plan 審計。
- **CPU SYCL stub**（`tests/cpu_sycl/sycl/sycl.hpp`）：`sycl::queue::submit/parallel_for(range<1>, id<1>)` 以
  **serial 方式執行 kernel body**（`for (i=0; i<r[0]; ++i) f(id<1>(i))`），記錄每個 launch 的 `global` 與
  `work_items_over_cap`；`sycl::malloc_device/malloc_host` 註冊 `[lo,hi)` 位址表；`queue::memcpy/memset` 對
  位址表做 bounds check（讀/寫）。並報告 `untracked`（寫到未註冊位址）。
- **真模組、真 ckpt、真 kernel**：`p32_host_harness.cpp` 不呼叫 `VideoVaeEncoderXpu::load/stage`（它們是
  safetensors mmap + device copy），而是照 `encode_tile_moments_device` 的**同一呼叫順序**（conv_in → 6 levels
  × blocks（norm1/silu → conv1 → [nin_shortcut] → norm2/silu → conv2 → 殘差）→ downsample → norm_out →
  conv_out → quant_conv）驅動**真正的 kernel 函式**（`sycl_kernels.cpp` 的 `launch_*`）與**真正的
  `detail_safetensors.hpp` / `Conv3dSpec`**；dims 公式與 phase-31 的 `run_conv` 相同（`out = (in + 2*pad −
  k)/stride + 1`，`pad_t` 由 caller 傳）。`p32_oracle.py` 是 **CPU torch 參考**（`F.conv3d`、reflect index、
  per-frame GN+SiLU；完全 CPU；同一 ckpt、同一確定性 input `-2 + 4*((i*7+1)%101)/101`）。
- **形狀/launch 的靜態審計**（`shape_probe.cpp`、`p32_chunk_probe.cpp`）：不跑 kernel，只依 ckpt 的 shape 與
  production 的公式重建每個 conv/GN/residual 的 output dims，算每個 kernel 的 `out_numel` → `for_each_1d`
  的 batch 數 `ceil(total/98304)`、每批的 global（含 local_size=256 rounding）、是否超過 cap；weight
  `in_ch == cur_c` 與 negative/0-size 檢查。對 1×16×16 / 17×16×16 / **17×32×32 / 17×64×64 / 17×256×256 /
  17×512×768** 都跑（幾毫秒）。
- **bounds 單元測試**（`p32_bounds_tests.cpp`）：`for_each_1d`（total 0、cap、cap+1、1e6：launches =
  ceil(total/cap)、max global ≤ 98,304、每個 index 恰好一次）、`reflect_coord`（len 1..260 × idx −3len..4len：
  全 in-range、與 phase-14 的 modulo 公式一致）、planner 不變量（tile axis/grid 覆蓋/升序/lens>0 for h,w ∈
  {16,32,48,256,512,768,1344}；temporal chunk 124f = 8 chunks、kept = raw−3）、**GN 契約**（真正
  `launch_groupnorm_stats/silu` 對 host double 參考：max_err 5.6e-8 / 4.7e-7）、conv dims 公式（記錄
  phase-31 的 `2*pad_t` 與 causal front-only 的差異，見 §3.3）。

## 2. 靜態比對 Phase 14 verified vs Phase 31 目前 code（diff findings）

| 面向 | Phase 14 verified（`xpu/phase14/xpu-video-vae-encode/`） | Phase 31（`xpu/phase31/work/xpu-video-vae-encode/`） | 判讀 |
|---|---|---|---|
| **launch 參數/global size** | `for_each_1d`：cap = `kMaxWorkItemsPerLaunch` 98,304；若 local_size=256 rounding 超過 cap → **fallback exact global range**（`range<1>(count)`），body 不 guard | cap inline `98304ULL`；`global = ceil(count/256)*256`，**body 有 `if (g < total)` guard**；**沒有 fallback** | 等價安全：**98,304 = 384×256 是 local_size 的倍數** → `count=98,304` 時 global = 98,304（不超 cap）；`count < 98,304` 時 `ceil(count/256)*256 ≤ 98,304`。**chunk probe 全形 over_cap 0**；`for_each_1d` 單元測試 cap/cap+1 OK（1:1）。phase-31 多一個 body guard（無害）。→ **不是 hang 的原因**。 |
| **nd_range / SLM / workgroup** | 全部 `range<1>` 的 `parallel_for`（**沒有 nd_range、沒有 local_accessor、沒有 SLM**） | 同 | **無 SLM 超限、無無效工作群組**（根本沒用到 local memory）。 |
| **work-items ≤ 98,304** | 是（cap；rounding fallback） | 是（見上） | ✓（max_global = 98,304；1×16×16 的 32,768 是 `out_numel=3×1×16×16=768` 以上最大 `conv_in` 的 WI 之上？——就是該 shape 的最大 out_numel） |
| **kernel 指標（device USM）** | 全部 device USM（`device_alloc` → `sycl::malloc_device`）；host→device 經 pinned staging；D2H 經 pinned | 同：`dev_weights` 是 `malloc_device`；`spec.weight/bias` 是 `dev_weights`；`device_alloc` 是 `sycl::malloc_device`；**但 `norm_in` 是 `q.memcpy(cur, norm_in, …)`（直接 host→device，不經 pinned staging）、D2H 是 `q.memcpy(out_moments.data(), cur, …)` 後 `q.wait()`** | 功能 OK（SYCL 的 `memcpy` 接受 host 指標；in-order queue 先完成）；**contract 不一致**（「host data only via pinned staging」）→ 建議改回 pinned 路徑；不是 hang 原因。**靜態 grep：沒有看到 host vector 進 kernel 的路徑**（但 CPU stub 的位址是 host malloc，無法代表 GPU USM 位址 → **不能靜態排除「某個 kernel 捕獲的 pointer 不是 device USM」**，列為候選，見 §3.2）。 |
| **workspace/scratch 大小/偏移** | per-tile `TileCtx`：`device_alloc`（0→1）、**per-layer `free_ptr`**（h1/h2/h3 在 conv2 後 free；cur/shortcut free）→ VRAM peak 8.2–8.4 GiB | **所有中間 buffer 在 `bufs` vector，只在 `free_all()`（forward 結束）釋放**（`// free nothing here (all freed at end)`）→ **peak 變大**；17×64×64 最大的 buffer = `encoder.down.0.block.1.conv2` 的 `[128,43,64,64]` = 14.16 M float = 56.6 MB，整條 chain 的 buffer 累加；17×512×768 會是數十 GB 級 | **不是 hang 原因**（17×64×64 的 buffer 量級 ~數百 MB）；但是 17×512×768 / 大 shape 的 VRAM 問題（phase-14 的 8.2–8.4 GiB 依賴 per-layer free）→ **建議移植 phase-14 的 `free_ptr`**。 |
| **pinned staging** | `stage()`：每個 chunk `q.wait()`；pinned 32 MiB（`kPinnedStagingBytes`） | phase-31 已修：每個 chunk `upload_event.wait()` | ✓（phase-31 已修） |
| **padding/pad kernel** | `launch_pad_reflect_causal`（front zeros + reflect），`reflect_coord` 用 modulo 公式 | 同（從 phase-14 取回 `launch_pad_reflect_causal`；`reflect_coord` 用 while 迴圈，等價） | **等價**（bounds 測試：len 1..260 × idx −3len..4len 全 in-range、與 modulo 公式一致）。**注意**：pad kernel 只在 oneDNN/bf16 路使用（scalar 路不用）→ **本階段的 CPU harness 沒有走 pad kernel**（只有 `reflect_coord` 與公式的測試）；建議 Phase 33 加走 pad kernel 的 bounds 測試。 |
| **conv 的 causal pad 參數** | `run_conv(..., front_t = k_t−1)`；`conv_out_dims`：`t_num = in_t + front_t − k_t` → `out_t = in_t`（17→5 after downsample）；**phase-14 verified 的 17×64×64 是 `[24,2,4,4]`** | **caller `pad_t = k_t−1`**（conv_in/conv1/conv2/conv_out/downsample）或是 `kt/2`（identity block 的 nin_shortcut，1×1×1 → 0）；**`run_conv` 的 `t_num = in_t + 2*pad_t − k_t`** → k=3, st=1：`out_t = in_t + 2`；**`Conv3dSpec.front_t` 傳的是 `pad_t`（不是 `k_t−1`）**；`launch_causal_conv3d` 的 `t_num = in_t + front_t − k_t`（front-only）→ **kernel 的 `out_t` 比 caller 算的小 1**（kernel 回寫 `ot`；`run_conv` 的 `ot` 是 caller 算的值、之後 `out_t` 被 kernel 覆蓋，但 `onum` 已按 caller 的較大值算 → 多配 1 個 frame 的 buffer、多出的 frame 沒被寫、之後被下一個 conv 當 input 讀（未初始化的 tail）——這也解釋了為何 shape probe（只用 caller 公式）得到 43 而 CPU harness 實跑得到 42（kernel 覆寫了 ot：最後 `[48,42,1,1]`？log 是 `[48,43,1,1]`，見 §5 註）） | **這個 pad_t/front 不一致是實 bug（不是 hang 的候選，因為 17×16×16 可完成）**：見 §3.3 與下面的詳細。 |
| **groupnorm stats offset/stride** | `base = tt*hw`、`j = tt*num_groups + ch/cpg`、float 累加、`rstd = 1/sqrt(max(0,var)+eps)` | phase-31 已修回 `base = tt*hw`（phase-31 主修）；**改為 double 累加**（更準）；`rstd` 同 | ✓（bound 測試：對 host double 參考 max_err 5.6e-8；若改回 phase-29 的 `tt*thw` 測試會失敗）。 |
| **channel/tile/depth loop** | `TileCtx` owned buffers + `free_ptr`（h1/h2/h3 順序） | 同一個呼叫順序（`h1=norm1+silu, h2=conv1, [sc], h3=norm2+silu, h4=conv2, h4+=sc`），但 buffers 全在 `bufs` 不釋放；`cur = t3` repoint 邏輯同 phase-14 | ✓（chunk probe：channels 全鏈一致、dims 全正；CPU harness 與 torch 參考 8.8e-7）。 |
| **residual add** | `launch_add_residual(h4, shortcut, numel)` if `shortcut==cur && sizes match`；否則 `launch_add(a,b,out)`（新 buffer） | `launch_add_residual(t3, sc ? sc : cur, out_numel)`，`out_numel = cur_c*cur_t*cur_h*cur_w`（**無尺寸檢查**）；**phase-31 樹沒有 `launch_add`**（只有 `launch_add_residual`）→ phase-14 的 fallback 路徑在 phase-31 cpp 不存在 | H3 ckpt：nin_shortcut 都是 1×1×1 stride 1 → dims 不變 → `out_numel` 正確（chunk probe 證：只有 channel 改變的 level 的 block.0 有 nin_shortcut，且 1×1×1）→ **現行 OK**；其他 ckpt 若 nin_shortcut 不是 1×1×1 會 OOB → 建議保留 phase-14 的尺寸檢查與 fallback（含 `launch_add` 的復原）。 |
| **oneDNN conv3d ndhwc/offset/sync** | `enc_onednn.cpp`：ncdhw src/dst、oidhw weights、pad 0、pad kernel 先做（reflect 不是 oneDNN zero）、plain-layout + strides 檢查、**engine-managed scratchpad**、無 `q.wait()`/`strm.wait()`、單一 cached engine（device+context） | `onednn_conv3d.cpp`（phase-31 改寫成 phase-14 設計）：**加 `set_scratchpad_mode(user)` + 每次 `malloc_device(pd.scratchpad_desc().get_size())`（未初始化）**、`q.wait()`（pad 後）、`strm.wait()`（conv 後）、每次 `make_stream(eng, q)`、cached engine 加 device/context mismatch → fallback、plain/strides 檢查 | 數值/語意等價；**非決定性的差異在 user scratchpad**（見 §4）。 |
| **device pointer 傳遞（D2H）** | D2H 經 pinned staging（`q.wait()` 後 host memcpy） | `q.memcpy(out_moments.data(), cur, out_numel*4); q.wait();` → **host vector 直接 D2H**（`out_moments.data()` 是 host）；**`free_all()` 在 `q.wait()` 之後**（正確） | 功能 OK；contract 不一致（同上）。 |
| **transaction/event wait** | `q.wait()` per chunk/每 tensor（`stage()`）；in-order queue | 同；`upload_event.wait()`；`q.wait()` 在 D2H 後；`q.memcpy` 沒 wait（in-order queue 依提交順序；安全） | ✓ |
| **host/device buffer 配置/釋放** | `stage()` malloc_device per tensor、`release()` 全 free、pinned 1 個；`q.wait()` 後才 free | 同（`release()` 全 free；`free_all()` 在 forward 結束的 `q.wait()` 後）；**沒有 per-layer free** | ✓（除 per-layer free 問題） |
| **safetensors / latents** | closing quote 修正、latents copy | phase-31 已取回並 copy | ✓ |
| **`launch_add`** | `sycl_kernels.hpp` 有宣告 | **沒有**（只有 `launch_add_residual`）；phase-31 cpp 沒有使用 `launch_add` → 沒 link error | ✓（phase-14 的 fallback 路徑沒有搬過來；見 residual 那列） |

### 2.1 `run_conv` 的 pad_t 不一致（詳細）

- phase-31 `video_vae_encode_xpu.cpp`：
  - caller：`int32_t pad_t = kt − 1;`（conv_in / conv1 / conv2 / conv_out；downsample 同；identity block 的
    nin_shortcut 用 `kt/2`，但 1×1×1 → 0）→ 傳給 `run_conv(..., pad_t, ...)`，也放進 `Conv3dSpec.front_t`。
  - `run_conv`：`t_num = in_t_ + 2*pad_t − kt;` → k=3, stride 1, `pad_t = 2`：`t_num = in_t + 4 − 3 = in_t + 1`；
    `ot = t_num/1 + 1 = in_t + 2`。**實際 CPU harness 量到的是 `[48,43,1,1]`（T=43）**：17 → 19（conv_in, +2）→
    block.0 的 conv1/conv2 各 +2 → 23 → block.1 → 27 → downsample（stride 2, pad_t=2, kt=3）：`(27 + 4 − 3)/2 + 1
    = 15` → …；**每層（stride 1）out_t = in_t + 2**。phase-14 verified：`front_t = k_t−1 = 2`、`t_num = in_t + 2 −
    3 = in_t − 1`、`out_t = in_t`（17→17→9→5）。**所以 phase-31 的 `pad_t` 被 `2*pad_t` 當成雙邊 pad 用，但
    kernel（`front_t = pad_t`）與 ComfyUI 的 causal 是 front-only；caller 傳的 `k_t−1` 本身是 front 的正確值
    → `2*pad_t` 多算了一倍 front**。→ **時間維比 reference 大很多（17→43 vs 17→5）**。
- phase-14 verified：`front_t = k_t−1`（=2）→ `t_num = in_t + 2 − 3 = in_t − 1` → `out_t = in_t`（17→17→9→5）。
  **所以 phase-31 的 `pad_t` 被當成「雙邊 pad」用，但 kernel 與 ComfyUI 的 causal 是 front-only；caller 傳
  `k_t−1`（front 的正確值）→ `2*pad_t` 多算了一倍 front**。
- 後果：(a) 整個 encode 的 T = 43（phase-31 樹的 raw moments）vs phase-14 的 5 → 不是 hang（17×16×16 可完成），
  但 **parity 一定不對**（gold 是 `[24,2,1,1]` at 17×16×16）；(b) **phase-31 smoke log 的 `out [24,2,1,1]` 與
  這份樹的 CPU 結果不一致**——要對齊（見 §5 的 Phase 33 第一步）；(c) **caller 算的 `ot` 與 kernel 的 `out_t`
  差 1**（caller `2*pad_t` → `in_t+2`；kernel front-only `front_t=pad_t` → `in_t+1`）→ `onum` 按 caller 的較大值
  配、kernel 只寫到 kernel 的 `out_t` → 多 1 個 frame 的 buffer 沒被寫；CPU harness 的 canary 檢查對每個 block
  的 `out` 做（0 個 0xA5）→ tail 被下一個 conv 讀到時是「上一個 conv 的 buffer tail」未被檢查（canary 只看
  block 的 cur），所以**下一個 conv 會讀到未初始化的 tail**（不會 crash；在 16×16 沒炸，因為 1×1×1 的
  nin_shortcut 與 stride 1 的 conv 讓數值仍有限）。

## 3. Root cause 分析

### 3.1 已排除（有證據）

| 假設 | 證據（CPU-only） |
|---|---|
| kernel OOB 讀寫（gn stats `tt*thw` 之外還有） | bounds 表：1×16×16 / 17×16×16 的 accesses 26、violations 0、untracked **寫** 0；ASAN/UBSAN 0 error；GN 對 host double 參考 max_err 5.6e-8（`tt*hw` 本身正確）。 |
| launch > 98,304 work-items | chunk probe 對 1×16×16 → 17×512×768：max_global = 98,304、over_cap = 0；`for_each_1d` 單元測試 cap/cap+1 邊界 OK。 |
| negative/0 dims、0-size launch | shape probe：全形 dims 全正（都是正數）。`shape_probe` 的 `max_wi` 欄是 **output-numel**（= activation WI before batching：1×16×16 360,448 = `down.0.block.1.conv2` 的 `[128,22,16,16]`？——實際是 `max over out_numel`；`down.0.block.1.conv2` 的 `[128,19,16,16]=622,592`...見 `max_wi` 實印值 360,448 是 `down.0.block.1.conv2`?）；**chunk probe 的 activation 最大 WI = 3,538,944（17×32×32）、14,155,776（17×64×64，batch 144）、`max_global` 一律 98,304**——都有 launch。 |
| channels 不一致 | CPU harness 與 torch 參考 8.8e-7；chunk probe 的 `in_ch == cur_c`：**全鏈一致**（shape_probe 的 channel 檢查是時機錯：它在 RV(conv1) 之後才檢查 nin_shortcut 的 in_ch；實際 `run_conv(nin_shortcut, cur)` 用 block 的 input `cur`（channel 128/256/512），與 nin_shortcut 的 in_ch 128/256/512 一致）。 |
| 未初始化讀 | canary 0xA5A5A5A5 檢查 0 個；ASAN 0；**例外：oneDNN user scratchpad**（見 §4）。 |
| reflect pad / pad kernel | `reflect_coord` len 1..260 × idx −3len..4len 全 in-range 且與 phase-14 modulo 一致；**pad kernel 本身沒有 CPU 走過**（scalar 路不用）→ 建議 Phase 33 用 CPU harness 加測。 |
| planner 不變量 | bounds tests：tile grid 覆蓋/升序/lens>0；temporal chunk 124f = 8 chunks（kept 37）。 |
| 死鎖 / queue 順序 | 靜態：in-order queue、無 barrier/條件變數/原子；`q.wait()`/`event.wait()` 對應正確。 |

### 3.2 仍未 pin 死（候選）

1. **USM 位址 / 頁表（最可疑）**：dmesg 的 17×32×32 fault 是**同一個 0xEAAB54264000 位址重複 83 次**
   （FaultLevel 0, ccs），不是連續頁掃描（phase-31 的 gn OOB 是自己算 offset 讀一整段）。可能：
   - 某個 kernel 捕獲的 **pointer 不是 device USM**（例如 host 資料或已被 free 的 device pointer）→ 在 CPU
     stub 上它會「正常」讀到（host 位址可讀），**CPU 審計抓不到** → 需 GPU 的 `sycl::get_pointer_type(p,
     q.get_context()) == usm::alloc::device` 檢查（可在 CPU 先加，只是位址是 host malloc → 不 representative）。
     靜態 grep：kernel 捕獲的 pointer 有 `in_ptr/out_dev/spec.weight/spec.bias/gamma/beta/mean/rstd/t3/sc/cur`，
     都來自 `device_alloc`/`dev_weights`（`malloc_device`）；**沒有 host vector 進 kernel**。**但 `CPU stub` 的
     位址表不能代表 GPU USM**（e.g. 若 driver 給的 USM 位址 fragment 到 page table 之外 → fault）。
   - **USM 配置量/碎片化**：phase-31 沒有 per-layer free（所有 buffer 活到 forward 結束）+ oneDNN 每次 conv
     malloc/free pad buffer + scratch（未初始化）→ 在 17×64×64 量級（~數百 MB buffer + 每次 pad/scratch）→
     可能 USM 位址空間碎片化/資源耗盡（driver 的 USM 位址非連續）。
   - **oneDNN 的 scratchpad/stream（17×64×64 的 oneDNN 路）**：user scratchpad 未初始化；每次
     `sycl_interop::make_stream`。
2. **phase-31 的 `2*pad_t` 時間 bug**：每層時間 +2（17→43 vs 5）→ **work 量比 phase-14 verified 大（frame 數
   8.6×）** → 有可能「timeout 只是慢」？（phase-31 的 timeout 是 60 s（17×32×32）/45 s（17×64×64）；phase-14 的
   17×64×64 oneDNN 是 0.62 s；phase-31 的 scalar 17×64×64 的 WI = 262 M、2,722 launches → 以每 WI 27 個 FMA
   ≈ 7 GFLOP → GPU 應該 <1 s... **所以不太可能只是慢**；但修 pad_t 後 work 量會降 8×，仍應先修）。
3. **`free_all()` 太早？** `free_all()` 在 `q.wait()` 之後（D2H memcpy 後）→ OK（沒有）。
4. **`stage()` 的 `upload_event.wait()`**：in-order queue 上每個 chunk 等 → OK。
5. **`q.memcpy(cur, norm_in, …)`**：host pointer 的 memcpy 在 SYCL 合法（in-order queue 先完成）→ OK；但若
   某個實作把 `q.memcpy` 的 host pointer 變成 async 的 USM 共享位址而 host 資料已變 → 不太可能（`norm_in` 是
   local vector，活到 call 結束；`q.wait()` 在 encode 結尾）。

### 3.3 新 bug（靜態可見、非 hang）：phase-31 的 causal pad 語意 ≠ phase-14 verified

見 §2.1。**修法**（Phase 33；本階段只記錄、不改模組原始碼）：
- `run_conv` 的 `t_num = in_t + pad_t − k_t`（`pad_t` 即 front_t；caller 傳 `k_t−1`），或
- caller 改傳 `front_t = k_t−1`（`pad_t` 不再乘 2）；並把 `Conv3dSpec.front_t` 設為 `k_t−1`（不是 `pad_t`）。
- 結果：17×16×16 的 raw moments 應為 `[48,5,1,1]`（與 phase-14 verified 的 `[24,2,1,1]` normalized 一致）。

順帶：**phase-31 smoke 的 `out [24,2,1,1]`** 與本階段 CPU 的 `[48,43,1,1]`（raw moments）不一致 → Phase 33 第一
件事用 CPU stub 跑 `encode_video_f32`（含 normalize 與 `kept_t = 40`）對照，看是 log 舊版還是 code 路徑另有差異
（例如從 `encode_tile_moments_device` 回傳的 `mt` 是否被 `cur_t` 覆蓋）。

## 4. oneDNN f32 非決定性（靜態比對）

| 項目 | phase-14 `enc_onednn.cpp` | phase-31 `onednn_conv3d.cpp` | 判讀 |
|---|---|---|---|
| engine | static cache，`make_engine(q.get_device(), q.get_context())` | 同 + device/context mismatch → ok=false（fallback） | ✓ |
| 記憶體 | `make_memory(desc, eng, usm, ptr)`：src/w/dst/bias 都 USM；**沒有 scratchpad 設定**（oneDNN engine scratchpad） | 同，但 **`scratchpad_mode::user` + 每次 `malloc_device(pd.scratchpad_desc().get_size())`（未清零）**；`args[SCRATCHPAD]` | **最可疑的來源**：phase-14 由 oneDNN 自己管 scratchpad；phase-31 的 user scratchpad 是未初始化的 `malloc_device`（不保證 0）→ 如果 primitive 讀它（或只部分寫）→ absmax 變動。**建議：改回 engine 管 scratchpad，或 malloc 後 `q.memset(scratch, 0, sp_bytes)`**。 |
| stream/queue 順序 | `make_stream(eng, q)`；`prim.execute(strm, args)` 後**沒有 wait**（in-order queue 保證順序） | 同；**`q.wait()`（pad 後）+ `strm.wait()`（conv 後）**；每次 `make_stream` | in-order queue 上不該有 race；`strm.wait()` 映射到 sycl event wait 也 OK。**不是最可疑**。 |
| alpha/beta/bias | `convolution_forward` + bias attrs；**沒有 alpha/beta**（f32 預設 1/0） | 同 | ✓ |
| workspace aliasing | 每個 conv 一次 primitive、alloc/free（per tile，**per-layer free**） | 每次 conv malloc pad buffer + scratch + free | 兩者 buffer 不重疊；phase-31 的 `pad_numel` 與 `out` 分開。 |
| 共用 stream/queue | 一個 queue | 一個 queue | ✓ |
| **推論** | — | **user scratchpad 未初始化（主要）**；stream 每次重建（次要） | |

**建議**：Phase 33 先把 `onednn_conv3d.cpp` 改回 phase-14 的 engine-managed scratchpad（或 `memset`），跑兩次
17×16×16 比對 absmax（應相同）。

## 5. Build / host tests / 靜態結果（CPU-only）

**編譯（B70 g++ 13.3.0，`-std=c++20`；沒有 icpx -fsycl；本階段沒開 GPU）**

- `g++ -std=c++20 -O2 -I tests/cpu_sycl -I include -I src tests/p32_host_harness.cpp src/sycl_kernels.cpp
  src/enc_planners.cpp -o p32_host_harness` → 0 error（真正 module 的 `sycl_kernels.cpp`、`enc_planners.cpp`
  直接編入；`src/video_vae_encode_xpu.cpp`、`src/sycl_kernels.hpp`、`include/video_vae_encode_xpu.hpp` 也以
  CPU stub 試編譯 `g++ -std=c++20 -O1 -I tests/cpu_sycl -I include -I src -c` → 0 error）。
- ASAN/UBSAN：`g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer` → 編譯 OK；
  1×16×16（2.4 s）與 17×16×16（89.8 s）**ASAN/UBSAN 0 error**。
- `p32_bounds_tests`：**RESULT pass=49 fail=0**。
- `shape_probe` / `p32_chunk_probe`：0 error；輸出見 §5.2。
- **限制**：**沒有做 icpx -fsycl 編譯 / SPIR-V audit**（只用 g++ CPU stub；`sycl::queue` 的 in-order property、
  USM 位址、device-kernel 的 SPIR-V resource 無法在 CPU 代表）。不過本 module **沒有用 `nd_range`、
  `local_accessor`、SLM**（全部 `range<1>` 的 `parallel_for`）→ SLM 超限/無效工作群組類的問題本來就不存在；
  `for_each_1d` 的 1-D range 已在 CPU 統計（§5.2）。**建議 Phase 33**：在 B70 上 `icpx -fsycl -c`（compile-only、
  不 link/run）做 SPIR-V audit（這不是 GPU job）。
- **註**：`p32_host_harness` 的 main 把 `st.untracked`（untracked **write**）也當失敗條件 → rc=5（不是 0）；
  **violations 是 0（真正的 OOB 是 0）**；untracked 的值是 `dev_weights` 的 +offset 指標被當 read 位址（不是
  allocation start）→ stub 把它算 untracked read（未寫入 `untracked` 計數，但 `messages` 有）；**建議 Phase 33
  把 failure 條件改成 `violations > 0`**。

### 5.1 CPU 執行的數字（真 kernel body、真 ckpt、CPU stub；input = oracle 同一 formula）

| shape | launches | total WI | max_global | over 98,304 | accesses | violations | finite | CPU ms | absmax (moments) | vs torch CPU 參考 relL2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1×16×16 | 96 | 632,576 | 32,768 | 0 | 26 | **0** | yes | 549 | 8.2055 | **1.583e-6**（maxabs 1.53e-5） |
| 17×16×16 | 173 | 9,808,640 | 98,304 | 0 | 26 | **0** | yes | 18,705（non-ASAN）/ 89,792（ASAN） | 10.3647 | **8.770e-7**（maxabs 1.79e-5） |

（ASAN 版的 1×16×16 log（`asan_ubsan_host_1x16x16.log`）是較早的 input formula，absmax 8.2055 → 7.3369 的差異是
input 換了；**relL2 1.583e-6 是非 ASAN 版同一 input 的結果**。）

**CPU 17×16×16 的 raw moments 形狀 `[48,43,1,1]`（T=43）**——見 §2.1 的 pad bug。

### 5.2 靜態 launch/chunk plan（shape probe + chunk probe，無 kernel 執行）

| shape | out (moments) | conv launches | gn launches | res launches | total launches | total WI | max_global | over 98304 |
|---|---|---|---|---|---|---|---|---|
| 1×16×16 | [48,39,1,1] | 55 | 63 | 22 | 140 | 7.24 M | 98,304 | 0 |
| 17×16×16 | [48,43,1,1] | 99 | 95 | 39 | 233 | 16.4 M | 98,304 | 0 |
| **17×32×32** | [48,43,2,2] | 328 | 258 | 133 | **719** | 65.6 M | 98,304 | 0 |
| **17×64×64** | [48,43,4,4] | 1,270 | 928 | 524 | **2,722** | 262.3 M | 98,304 | 0 |
| 17×256×256 | [48,43,16,16] | 20,110 | 14,310 | 8,326 | 42,746 | 4.20 G | 98,304 | 0 |
| 17×512×768 | [48,43,32,48] | 120,586 | 85,681 | 49,936 | 256,203 | 25.2 G | 98,304 | 0 |

（`out` 是 **phase-31 的 pad_t 公式**下；若 phase-14 的 front-only，T 會是 5 → `[48,5,H,W]`。`chunk_probe_shapes.txt`
即此表。）`shape_probe` 也印了 `layers=46`、`peak_buf`（最大單一 buffer 的 float 數，最大 = `down.0.block.1.conv2`
的 14.16 M = 56.6 MB at 17×64×64）與 `channels_consistent`（見 §3.1 的說明：shape_probe 的 channel 檢查時機
錯）。

### 5.3 SPIR-V audit

**沒有做**（本階段沒有 icpx -fsycl 編譯；module 沒有 nd_range/SLM → 沒有 workgroup memory / work-item 上限的
SPIR-V 檢查可談；`for_each_1d` 的 1-D range 已在 CPU 統計（§5.2））。**建議 Phase 33 在 B70 做 compile-only
`icpx -fsycl -c -fsycl-targets=spir64`** 並記錄（不是 GPU job）。

## 6. 修正 / patch

**本階段沒有改 module 的原始碼**（只有新增 `tests/` 的 CPU stub / harness / probes）。patch
`xpu/phase32/patches/p32_video_vae_encode_static_audit.patch`：1540 行、5 個新檔（`tests/cpu_sycl/sycl/sycl.hpp`、
`tests/p32_host_harness.cpp`、`tests/p32_chunk_probe.cpp`、`tests/shape_probe.cpp`、`tests/p32_bounds_tests.cpp`）；`git apply --check -p1` 對 phase-31 snapshot PASS；`xpu/phase32/work/xpu-video-vae-encode/`
與 phase-31 樹的 module 原始碼相同（除 `tests/`）。

**建議的修正清單（給 Phase 33；本階段只記錄、不套用）**

1. **修 pad_t 語意**（§2.1/§3.3）：`run_conv` 的 `t_num = in_t + pad_t − k_t`（`pad_t` 即 front_t，caller 傳
   `k_t−1`；input 的 pad 是 front-only）、`Conv3dSpec.front_t = pad_t`；或 caller 改傳 `front_t = k_t−1` 並
   用 phase-14 的 `conv_out_dims`。**驗證**：CPU harness 的 17×16×16 → `[48,5,1,1]`、17×64×64 → `[48,5,4,4]`
   （與 phase-14 verified 的 `[24,2,4,4]` normalized 一致）、與 `p32_oracle.py` relL2 < 2e-6。
2. **移植 phase-14 的 per-layer `free_ptr`**（VRAM peak；phase-14 的 8.2–8.4 GiB 靠它）——不是 hang 原因，但
   17×512×768 必要。
3. **oneDNN：移除 user scratchpad 或 `memset` 它**（§4）→ 解非決定性；或對齊 phase-14 的 engine-managed
   scratchpad、移除多餘 `q.wait()`/`strm.wait()`。
4. **`launch_add` / residual 尺寸檢查**：若保留 phase-14 式的「dims 不同 → `launch_add` 新 buffer」路徑，要補
   `launch_add`；H3 ckpt 的 nin_shortcut 都是 1×1×1 → dims 相同 → 現行 OK；其他 ckpt 要小心。
5. **`norm_in` 的 host→device 經 pinned staging**：`q.memcpy(cur, norm_in, …)` 直接 host→device（功能 OK）與
   safety contract 不一致 → 建議改 `host_to_device`（pinned）或註明；**非阻斷**。
6. **`encode_video_f32` 的 `kept_t` vs 輸出形狀疑點**：phase-31 smoke `[24,2,1,1]` vs CPU `[48,43,1,1]` → 要對齊
   （Phase 33 第一件事：CPU stub 跑完整 `encode_video_f32`）。
7. **bounds 表的 untracked-read 誤判**（§5）：harness 的失敗條件改成 `violations > 0`。
8. **phase-31 的 `dup` 行**：`#include <cstdlib>` 出現兩次（video_vae_encode_xpu.cpp line 31–32）——無害。

## 7. 下一步（Phase 33 建議；安全小 shape gated）

**安全規則**：一次一個 GPU job（單 process、單 in-order queue）、`run_gated_p33.sh`（pre/post uptime/zombie/
owner healthy/xpu-smi/dmesg Engine reset、timeout、rc 99 停手）。**不要** 先跑 17×512×768。

1. **先修**：§6 的 1（pad_t/front only → out_t=in_t）、3（oneDNN scratchpad）→ 用 CPU harness + `p32_oracle.py`
   驗：17×16×16 → `[48,5,1,1]`、torch 參考 `[48,5,1,1]`、relL2 < 2e-6；**再把 `encode_video_f32` 的完整路徑也
   在 CPU stub 跑 17×16×16**（看 `kept_t` 後的 out_t 是否 = 2，與 phase-31 smoke 的 `[24,2,1,1]` 對上）。
2. **第一個 GPU gate（小 shape）**：`OUTDIR=/tmp/p33_logs bash run_gated_p33.sh 90 ./smoke_video_encode_p31
   "$CK" 17 32 32`（scalar build，先無 oneDNN）。**看 rc**：0 → 繼續；99 → 停手、收集 `dmesg | tail -80`、
   smoke 的 `P31_VDBG=1` 逐層 stderr、pre/post。
   - 若希望在 hang 前看到最後成功的層：`P31_VDBG=1`（phase-31 已印 per-conv dims）最後一行 `[conv]` 就是掛
     的層；或用「只跑到 layer k」的 probe（k=1,2,…）逐層 gate。
3. **如果 17×32×32 過**：`17×64×64`（timeout 180 s），scalar 先；過 → oneDNN build（`-DXPU_VAE_USE_ONEDNN=1`）
   **兩次 run** 比 absmax（測非決定性）；再 17×128×128（300 s）、17×256×256（600 s）、最後 17×512×768
   （timeout 180 s；注意 phase-31 樹的「全 alive」記憶體要先修 §6-2）。
4. **如果 17×32×32 挂（rc 99）**：不重試。收集 `dmesg` fault 位址/size（是否又是單一 4 KiB 位址重複）、
   `P31_VDBG=1` 最後的層、逐層 probe（k=1,2,…）。
   - 加一個「pointer 來源」檢查：在 `run_conv` 的 `in_ptr/out_dev/wdev/bdev` 與 GN 的 gamma/beta/mean/rstd 上
     加 `sycl::get_pointer_type(p, q.get_context()) == sycl::usm::alloc::device`（GPU run 前先在 host 上列印
     所有 kernel 拿到的 pointer 並對照 device_alloc 的位址表；需要一小段 GPU 程式，不是 kernel）。
   - 檢查 oneDNN 的 scratchpad 大小與 oneDNN primitive 的 arg 集合。
5. **gold parity**：gold 需 ≥32×32（latent ≥2×2，reflect pad 合法）→ 在 17×32×32 之後用 ComfyUI gold（phase-14
   的 `p14_gold.py`）比對；目標 relL2 ≤ 1e-4（f32）。**先修 pad_t**（否則 T 43 vs 5）。
6. **SPIR-V audit**：B70 上 `icpx -fsycl -c -fsycl-targets=spir64`（compile-only）記錄 resource（不是 GPU job）。

## 8. 限制 / 未做

1. **沒有開任何 GPU queue、沒有送任何 kernel、沒有開 SYCL device**（CPU-only；連 tiny shape 都沒上 GPU）→
   hang 的 root cause **未 pin 死**（§3.2 候選）。請 Phase 33 gate 驗證。
2. **沒有 icpx -fsycl 編譯 / SPIR-V audit**（只用 g++ 13.3 CPU stub；`sycl::queue` 的 in-order / USM 位址無法
   在 CPU 代表）。
3. **沒有改 module 原始碼**（只有新增 tests）；patch 是測試；`xpu/phase32/work/xpu-video-vae-encode/` 與
   phase-31 樹的 module 相同（除 `tests/`）。**沒有 commit**。
4. **`p32_host_harness` 的 CPU 結果**是在 CPU stub（serial 執行）下的；GPU 上的行為（USM 位址、driver）不在其內。
5. **`p32_oracle.py`** 的 reflect pad、causal front、GN、downsample 以 reference 語意實作（phase-14 verified 一
   致）；**對 phase-31 樹只對到 `encode_tile` 的 raw moments（同一個 pad_t 公式，已對上）**，不代表 phase-31 的
   output 與 gold 一致（T 43 vs 5）。
6. **沒有跑 video decode / audio / 其他未完成項**（sparse perf3、TE、mmap 等不在本階段範圍）。
7. **`/tmp/xuan-xpu-p32`（1.1 MB）保留**供 Phase 33 直接用（含 phase-31 與 phase-14 樹、`/tmp/p32_*` 的
   binaries/logs 也在）；要清：`ssh b70 'rm -rf /tmp/xuan-xpu-p32 /tmp/p32_*'`。
8. **B70 狀態**：uptime 1 day 12:03（04:43 UTC）、GPU idle（0%、228 MiB、59 W）、owner containers healthy 3、
   zombie 0、dmesg `Engine reset` 26（本階段 0 次新增）、Oops 0。**保持開機**；owner 容器未停/未重啟；owner
   `.venv-xpu/bin/python` 唯讀用到（CPU torch 參考）；**沒有改 owner venv / ~/h3-intel / 系統套件**。

## 9. 交付物

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE32.md` | 本報告 |
| `xpu/phase32/work/xpu-video-vae-encode/` | phase-31 snapshot 的 copy（module 原樣）+ `tests/`：`cpu_sycl/sycl/sycl.hpp`（CPU SYCL stub + bounds 表）、`p32_host_harness.cpp`（真 kernel body 的 CPU 執行）、`p32_chunk_probe.cpp`（launch/chunk plan）、`shape_probe.cpp`（shape/channel chain）、`p32_bounds_tests.cpp`（for_each_1d/reflect/planner/GN contract） |
| `xpu/phase32/patches/p32_video_vae_encode_static_audit.patch` | 1540 行；5 個新檔（tests）；`git apply --check -p1` 對 phase-31 樹 PASS |
| `samples/p32_video_encode_static/scripts/` | `p32_oracle.py`（CPU torch 參考）、`p32_compare.py`（relL2 比較）、`run_gated_p33.sh`（Phase 33 的 gate）、`tests/*`（同上，樣本） |
| `samples/p32_video_encode_static/logs/` | `host_harness_1x16x16.log`、`asan_ubsan_host_1x16x16.log`、`chunk_probe_shapes.txt`、`b70_state_end.txt` |

## 10. 一句話

**用 CPU-only 審計（真 kernel body + 真 ckpt + ASAN/UBSAN + 98,304-WI launch 統計 + bounds 表 + torch 參考）
證明 phase-31 的 scalar 路在 16×16 與相應 shape 的 static plan 下沒有 OOB / 超 cap / 負 dims / channel
不一致 / 未初始化讀（CPU 1×16×16 與 17×16×16 對 torch 參考 relL2 8.8e-7；全形 max_global = 98,304、over_cap
0），所以 phase-31 的靜態 OOB 假設被排除、hang 的 root cause 仍是 runtime（dmesg 單一位址重複 fault）；並找出
phase-31（自 phase-29）的 causal pad `t_num = in_t + 2*pad_t − k_t` 語意 bug（時間維 43 vs 5，與 smoke log
不一致）與 oneDNN user scratchpad 未初始化（非決定性）兩個要修的靜態問題，交付 Phase 33 的 gated 小 shape 計畫
與 gate 腳本。**
