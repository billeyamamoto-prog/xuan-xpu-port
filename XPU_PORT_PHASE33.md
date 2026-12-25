# XPU 第三十三階段：修 pad_t／oneDNN scratchpad（+ CPU 找出的兩個回歸），CPU-verify 後 gated GPU 驗證 video VAE encode（item 111）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 12:48，沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE32.md`（CPU-only static audit；發現 pad_t `2*pad_t` 語意 bug 與 oneDNN user scratchpad 未初始化；hang 未 pin 死）、
`XPU_PORT_PHASE14.md`（video VAE encode 17×64×64 oneDNN 0.62 s relL2 1.77e-6；verified 的 front-only causal pad）、
`XPU_PORT_PHASE31.md`（1×16×16 / 17×16×16 可完成；17×32×32 / 17×64×64 timeout → xe reset，11 次 reset）。

**本階段一句話**：修掉 Phase 32 指出的兩個靜態 bug（pad_t front-only、oneDNN engine-managed scratchpad），
再加上 CPU 逐層對照（P33_DBG_ABS）**新找到的兩個 phase-16 起的回歸**（downsample 空間 pad 應是 (0,1,0,1) 不是對稱 1/1/1/1；
conv 的 `in_ch` 必須取自 weight shape[1]，phase-16 起的樹誤用 mutable `cur_c` → nin_shortcut 的 K/row-stride 變 2× → 讀 weight 越界），
以 CPU stub 驗 shape/time chain（17×16×16 → [48,5,1,1]、17×32×32 → [48,5,2,2]、17×64×64 → [48,5,4,4]）與 torch 參考 relL2 8.8e-7，
再做嚴格 gated 小 shape GPU：**17×16×16 → 17×32×32 → 17×64×64（scalar 與 oneDNN 各 2 reps）全部乾淨通過**，
output shape 正確、finite、run-to-run **bit-identical**、relL2 vs torch oracle **8.0e-7–3.0e-6**、
dmesg `Engine reset` **26 → 26 全程不變**（phase 31 同形狀 11 次 reset）、無 Oops、無 zombie、owner 容器 healthy 3。
**phase-31 的 17×32×32 / 17×64×64 hang 不再重現**；最可疑的根因是 `in_ch=cur_c` 造成的 weight 越界讀（USM 頁 fault 4 KiB
重複）＋ pad_t 讓時間鏈變 43 的工作量放大，這兩個都被修掉（見 §1.4、§5）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / patches** | `xpu/phase32/work/xpu-video-vae-encode/`（phase-31 模組原樣）→ `xpu/phase33/work/xpu-video-vae-encode/`；B70 `/tmp/xuan-xpu-p33`（同步）；patch `xpu/phase33/patches/p33_video_vae_encode_pad_scratchpad_fixes.patch`（882 行、8 檔；對 phase32 snapshot `git apply --check -p1` PASS、套用後與 phase33 樹 `diff -r` **IDENTICAL**）。**沒有 commit**。 |
| **修 1：pad_t front-only** | `video_vae_encode_xpu.cpp` `run_conv`：`t_num = in_t + front_t − k_t`（phase-29/31 是 `in_t + 2*pad_t − k_t`）；caller 的變數改名 `front_t`（`k_t−1`；identity-block nin_shortcut `k_t/2`=0）；`Conv3dSpec.front_t` 傳 front_t；加 `0 ≤ front_t < k_t` 檢查。**時間鏈 17 → 5（不是 43）**；17×16×16 raw moments `[48,5,1,1]`、normalized `[24,2,1,1]`。 |
| **修 2：oneDNN scratchpad** | `onednn_conv3d.cpp`：移除 `set_scratchpad_mode(user)` + 每次 `sycl::malloc_device(scratch)` 未初始化 + `DNNL_ARG_SCRATCHPAD`；改回 **engine-managed（library 預設）scratchpad**（= phase-14 verified 的設計）。同時移除 `void* scratch`。**結果：oneDNN run-to-run deterministic（3 reps bit-identical，relL2 0.0；phase 31 是 1.5764/1.7389 變動）**。 |
| **修 3（新發現；phase-16 起的樹，含 phase 31）：downsample 空間 pad** | phase-14 verified F4：reference Downsample3D = CausalConv3d(k=3, padding=(1,0,0), stride=(t,2,2)) → spatial `(top,bottom,left,right) = (0,1,0,1)`（space_stride==2 時），其餘 0。phase-16 起（含 phase 31）誤傳對稱 `(1,1,1,1)` → 每次 downsample 的空間邊緣 frame 值與 reference 不同（dims 相同，因為 pt+pb 一樣，所以 shape 檢查抓不到）。**修回 `(0,1,0,1)`**。 |
| **修 4（新發現；自 phase 16 起的回歸）：conv 的 `in_ch`** | `run_conv` 的 `Conv3dSpec.in_ch` 由 `cur_c` 改為 **`hw.shape[1]`（weight 的 in_ch）**，並用 `ich` 算 `fp_conv3d`/XMX 的 in_numel/w_numel/`in_bf16`。**phase-14 verified 用 `ich = hw.shape[1]`；phase 16 起的樹改用 mutable `cur_c`**（phase 16/17/…/31/32 都是）→ 在 **nin_shortcut** 分支（同一 block、conv1 之後）`cur_c` 已被 conv1 更新成 out_ch → 例如 down.1.block.0 的 1×1×1 shortcut `[256,128,1,1,1]` 用 `in_ch=256` 算：K=256（應 128）、`weight_stride`=256（應 128）→ **每 oc 讀過界 128 floats、整體讀過 weight USM 配置尾部 ~128 KiB**（最可能的 4 KiB 頁 fault 來源，見 §5）＋數值錯。 |
| **CPU 驗（先不開 GPU；B70 g++ 13.3 CPU SYCL stub）** | `p33_pad_scratchpad_tests` **pass=92 fail=0**（front-only dims、pad kernel 值/bounds、H3 shape chain、scalar conv bounds、downsample pad）；更新過的 `p32_bounds_tests` **pass=50 fail=0**（front-only == causal reference，0 mismatch；舊 `2*pad_t` 會差 12 cases 已記錄）；`p32_host_harness` 17×16×16：`[48,5,1,1]`、absmax 10.3647、relL2 **8.77e-7** vs torch oracle、violations 0、launches 173、max_global 98,304；`p32_chunk_probe`：17×16 173 launches/9.80 M WI、17×32 469/39.2 M、17×64 1,645/156.8 M，全部 max_global 98,304、over_cap 0；`shape_probe`：17×16→[48,5,1,1]、17×32→[48,5,2,2]、17×64→[48,5,4,4]。 |
| **icpx -fsycl 編譯（compile-only）** | 4 個 TU（video_vae_encode_xpu / sycl_kernels / enc_planners / onednn_conv3d `-DXPU_VAE_USE_ONEDNN=1`）**0 error**；scalar 與 oneDNN 兩個 smoke 都 link 成功。**沒有做 SPIR-V 檢視工具 audit**（module 沒有 nd_range/local_accessor/SLM，全部 range<1>）。 |
| **GPU gate（strict，單 process/單 in-order queue/hard timeout/pre-post）** | 依序 17×16×16 → 17×32×32 → 17×64×64，**scalar 與 oneDNN 兩個 build、每個 2 reps**（外加 17×16×16 的 `encode_video_f32` wrapper），**全部 rc=0**：shape 正確、finite=yes、nonzero=yes、2 reps **relL2 0.000000e+00（bit-identical）**、relL2 vs torch oracle 見表；`dmesg Engine reset` **26→26 每次不變**、Oops 0、zombie 0、healthy 3、GPU 0% idle 回前後。 |
| **GPU 數字（vs torch CPU oracle, p32_oracle.py 同 ckpt/同 input）** | scalar：17×16 **8.58e-7**（126 ms）、17×32 **1.46e-6**（382 ms）、17×64 **8.04e-7**（1,368 ms）；oneDNN：17×16 **3.01e-6**（23 ms warm）、17×32 **2.88e-6**（30 ms warm）、17×64 **2.33e-6**（71 ms warm）。1×16×16 scalar raw-unnorm **1.80e-6**。單 op parity（GPU vs CPU stub）：conv 1.87e-7、gn out 1.28e-7、gn stats 3.93e-8。 |
| **事故** | **本階段 0 次**：沒有 timeout、沒有 Timedout job、沒有 Engine reset、沒有 Oops、沒有 zombie、沒有 OOM。VRAM：xpu-smi GPU Memory Used 全程 228–415 MiB（一次 601 MiB 瞬態），無 overcommit。 |
| **hang 候選是否改變** | 是：phase-31 的 hang 形狀（17×32×32 / 17×64×64）在修完這 4 個 bug 後 **scalar 與 oneDNN 都通過**。最可信根因：**修 4（in_ch=cur_c → nin_shortcut weight 越界讀 ~128 KiB）** → 對應 dmesg 單一 4 KiB 位址重複 fault；**修 1（pad_t → 時間鏈 43 vs 5）** → 工作量 8.6×、43-frame buffer 的 USM 配置量變大，讓 fault/時間更糟。USM 位址/碎片化假設不再是主要候選。 |
| **交付物** | `XPU_PORT_PHASE33.md`（本檔）、`xpu/phase33/work/xpu-video-vae-encode/`（修好的 module + tests）、`xpu/phase33/patches/p33_video_vae_encode_pad_scratchpad_fixes.patch`、`samples/p33_video_encode_gate/{scripts,logs}/`（scripts：smoke_video_encode_p33.cpp、run_gated_p33.sh、p33_op_parity.cpp、p33_compare.py、tests/；logs：SUMMARY_p33_gate.txt、p33_logs_b70/、parity/、icpx_compile_audit.txt、cpu_tests_b70.log、b70_state_end.txt）。 |
| **B70 狀態（結束）** | uptime 1 day 12:48 連續；dmesg `Engine reset` 26（**本階段 0 次新增**，最後仍是 phase 31 的 127443）；Oops 0；GPU idle（0%、228–415 MiB、59 W 回 idle）；owner 容器 healthy 3；zombie 0。`/tmp/xuan-xpu-p33`、`/tmp/p33build`、`/tmp/p33_logs_b70` **保留**供核對（報告說明；清掉：`ssh b70 'rm -rf /tmp/xuan-xpu-p33 /tmp/p33build /tmp/p33_logs_b70 /tmp/p33_*.json /tmp/p33_*'`）；`/tmp/xuan-xpu-p32`（phase 32 留的）也在。**沒有**改 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟 owner 容器、沒有 reboot。 |

---

## 1. 修正（先 CPU，後 GPU gate）

### 1.1 pad_t 語意：front-only（`video_vae_encode_xpu.cpp`）

- phase-31（自 phase-29）：caller 傳 `pad_t = k_t−1` 給 `run_conv`，`run_conv` 用
  `t_num = in_t + 2*pad_t − k_t; ot = t_num/stride + 1` → k=3、stride 1 的每一層 `out_t = in_t + 2` → 時間鏈 17 → 43。
- 但 `Conv3dSpec.front_t` 傳的是同一個 `pad_t`，`launch_causal_conv3d` 的 body 是 front-only
  `t_num = in_t + front_t − k_t` → kernel 的 `out_t = in_t`，**caller 算的 `onum` 比 kernel 的 `out_t` 大 2 個 frame**
  （多配 buffer 的 frame 沒被寫）。**kernel 會把 `ot` 以參考參數覆寫成 front-only 的 in_t**，所以 phase-31 scalar 的
  實際鏈其實仍是 5（`launch_onednn_conv3d` 也把 `ot` 覆寫為 front-only）——這解釋了 phase-31 smoke log 的
  `[24,2,1,1]`（17→5→kept 2）。**phase-32 報告 §2.1 說「CPU 量到 moments [48,43,1,1]」是 shape/chunk probe（用 caller 的
  2*pad_t 公式）的數字；phase-32 的 CPU harness（front-only 的 conv_out_dims、`kt−1`）實際的 json 是 `[48,5,1,1]`**
  （`/tmp/p32_out_17x16.json`），與 torch oracle 8.77e-7 → 本階段 harness 維持 front-only，與 module 一致。）
- 修正：`run_conv` 的參數名改 `front_t`；`t_num = in_t + front_t − k_t`；檢查 `0 ≤ front_t < k_t`；
  `Conv3dSpec.front_t = front_t`；`fp_conv3d(..., front_t, ...)`。caller 的區域變數由 `pad_t` 改名 `front_t`
  （conv_in / conv1 / conv2 / conv_out / downsample 是 `kt−1`；identity-block nin_shortcut `kt/2`=0，與 phase-14 F4 一致：
  multi-frame front=2）。`quant_conv` 1×1×1：front_t 0。
- 驗證：CPU shape chain：1×16→[48,1,1,1]、17×16→[48,5,1,1]、17×32→[48,5,2,2]、17×64→[48,5,4,4]；
  harness 17×16→`[48,5,1,1]` absmax 10.3647，relL2 8.77e-7 vs torch oracle（同 phase 32 的 8.8e-7）。

### 1.2 oneDNN scratchpad：engine-managed（`onednn_conv3d.cpp`）

- phase-31：`attr.set_scratchpad_mode(dnnl::scratchpad_mode::user)` + 每次 conv
  `scratch = sycl::malloc_device(pd.scratchpad_desc().get_size())`（**未初始化**）+ `args[DNNL_ARG_SCRATCHPAD]`。
- 修正：不再設定 `primitive_attr`；`convolution_forward::primitive_desc(...)` 用預設（library 管理 scratchpad）；
  移除 `void* scratch`、`DNNL_ARG_SCRATCHPAD`、free。與 phase-14 `enc_onednn.cpp` 相同（phase-14 verified）。
  其它不變：pad kernel 先做（front-only causal + reflect spatial）、ncdhw/oidhw plain layout + stride 檢查、
  `q.wait()`（pad 後）、`strm.wait()`（conv 後）、fallback scalar。
- 驗證：oneDNN 17×16×16 3 reps → **relL2 0.0（bit-identical）**、absmax 10.364737；phase-31 的 1.5764 vs 1.7389
  非決定性消失。**沒有**做「同 process 多次 stage」或跨 process 的額外測試（同一個 smoke 內 reps 已經 bit-identical）。
- 註：本階段**沒動** `strm` 每次 `make_stream`、`q.wait()`/`strm.wait()`（in-order queue 上安全；不是 bug）。

### 1.3 downsample 空間 pad：(0,1,0,1)（`video_vae_encode_xpu.cpp`）

- 由 `P33_DBG_ABS` 逐層比對（見 1.4）發現：CPU harness/torch oracle 在 `down.0.downsample` 後開始分歧。
  phase-14 verified F4：`pt=0, pb=space2?1:0, pl=0, pr=space2?1:0`（reference Downsample3D 是
  `CausalConv3d(k=3, padding=(1,0,0)*, stride=(t,2,2))` → 只有 bottom/right reflect）。phase-31 傳
  `sp_pad ×4`（對稱 1/1/1/1）→ dims 相同（因為 pt+pb 一樣）但邊緣值錯。
- 修正：`const int32_t pt = 0, pb = space2 ? 1 : 0, pl = 0, pr = space2 ? 1 : 0;` 傳入 `run_conv`。
- 修後 `down.0.downsample` GPUs absmax 5.778753 == CPU 5.778753。

### 1.4 conv `in_ch`：由 weight 的 shape[1] 取得（新發現，最可能的 hang 根因）

- 逐層 debug（`P33_DBG_ABS=1`，見 §3）顯示修掉 1.1/1.3 後，**下一個分歧點在 `encoder.down.1.block.0.nin`**
  （CPU 2.495831 vs GPU 1.549738）。追碼：`run_conv` 的 `Conv3dSpec.in_ch` 用外層 mutable `cur_c`；
  `cur_c` 在**前一個 run_conv**（conv1）結束時已被更新為 conv1 的 out_ch（256），而 nin_shortcut 的 input 仍是
  block 的 input `cur`（128 ch）。→ spec.in_ch=256（weight 是 `[256,128,1,1,1]`）：
  - K = in_ch·kthw = 256（應 128）、`weight_stride = K` = 256；
  - 對 oc∈[0,255]：`w_row = weight + oc·256`，讀到 element `oc·256 + ic`（ic→255）：最大 65,535，
    而 weight 只有 256·128 = 32,768 elements（131,072 bytes）→ **讀過 allocation 尾端 131,072 bytes ≈ 128 KiB**；
  - 同樣的 bug 在 oneDNN 路也成立：`w_dims = {OC, IC=256, 1,1,1}`（實際 buffer 只有 256×128）→ oneDNN 讀過界。
  - 數值也錯（正確 in_ch=128 才對得上 torch oracle）。
- phase-14 verified 的 `run_conv` 是 `int32_t ich = hw.shape[1]`（見 `xpu/phase14/.../video_vae_encode_xpu.cpp:484`）→
  phase 16 起的 `cur_c` 是回歸（phase 16/17/…/31/32 的樹都是 `Conv3dSpec spec{wdev, bdev, cur_c, ...}`）。修法：`int32_t ich = hw.shape[1]`；`Conv3dSpec{wdev,bdev,ich,...}`；
  `fp_conv3d(ich, ...)`、XMX 的 `in_numel`/`w_numel`/`in_bf16` 也用 `ich`；VDBG log 改印 `ich`。
- 修後 GPU 1×16×16 raw-unnorm **relL2 1.80e-6** vs torch oracle（修前 0.48!）；17×16×16 **8.58e-7**；
  且 17×16/17×32/17×64 的 «GPU vs CPU harness 最差異» 消失。
- 注意：這個 bug 讓「phase-31 的 17×16×16 可以完成」只是剛好（越界讀落在仍 mapped 的 USM 頁內）；大 shape 的
  `in_ch` 錯誤使越界讀範圍變大（down.5.block.0 是 [1024,512,1,1,1] → in_ch 1024 vs 512 → 同樣 2×）再加上時間鏈 43
  → 更可能踩到未 mapped 的 USM 頁 → **4 KiB 位址重複 fault**，與 dmesg 相符，**這是最可信的 hang 根因**。

### 1.5 其他（未做／刻意不動）

- 沒有搬 phase-14 的 per-layer `free_ptr`（不是 hang 原因；之後大 shape / 512×768 需要，見 §6）。
- 沒有加「`launch_add` fallback 尺寸檢查」、沒有改 `norm_in` 的 host→device 直連 `q.memcpy` 為 pinned（功能 OK，contract
  不一致；非阻斷）；`#include <cstdlib>` 重複、harness 的 `untracked read` 誤判（harness 的 rc 只看 violations）沒動。
- 沒有做 SPIR-V 工具 inspection（compile-only icpx 通過；module 無 nd_range/SLM）。

---

## 2. CPU 驗證（先不開 GPU；B70 g++ 13.3 CPU SYCL stub；沒有任何 GPU queue）

**編譯（B70）**
- `g++ -std=c++20 -O2 -I tests/cpu_sycl -I include -I src tests/p33_pad_scratchpad_tests.cpp src/sycl_kernels.cpp src/enc_planners.cpp -o p33_pad_tests` → 0 error；run：**RESULT pass=92 fail=0**。
- 同法 build `p32_bounds_tests`（更新後）→ **pass=50 fail=0**；`p32_host_harness`、`p32_chunk_probe`、`shape_probe` 0 error。
- icpx -fsycl `-O3 -std=c++20`：`video_vae_encode_xpu.cpp`、`sycl_kernels.cpp`、`enc_planners.cpp`、
  `onednn_conv3d.cpp`（`-DXPU_VAE_USE_ONEDNN=1 -I $DNNL/include`）**全部 rc 0**；scalar smoke 與 oneDNN smoke link rc 0。

**新測試 `tests/p33_pad_scratchpad_tests.cpp`（92 checks）**
1. front-only dims：stride1 k3 17→17、stride2 k3 17→9/16→8、T=1→1、1×1×1 quant_conv 不變；**phase-31 的
   `2*pad_t` 會給 19（不是 17）**——regression guard；caller formula == kernel out_t（全 shape in use，mismatch 0）。
2. `launch_pad_reflect_causal`（oneDNN/pad 路）：C3 T4 H5 W7 front2 pt/pb/pl/pr=1 → 值 == host reflect/causal 參考（逐值 ==）、
   front frame 精確 +0.0f、**violations 0**（bounds 表）、padded dims → scalar out_t == T（front-only 一致）。
3. H3 shape chain：1×16→[48,1,1,1]、17×16→[48,5,1,1]、17×32→[48,5,2,2]、17×64→[48,5,4,4]。
4. scalar conv（真 kernel body）bounds：front-only stride1 k3 保持 dims、stride2 [3,4,4]→[2,2,2]、violations 0。
5. downsample (0,1,0,1)：dims 16→8（ceil）；並記錄對稱 (1,1,1,1) 給相同 dims（所以 shape 檢查抓不到，需 value-level 對照）。
   另 run kernel（one-hot input）finite、bounds。

**更新 `tests/p32_bounds_tests.cpp`**：`test_conv_dims_equivalence` 由「記錄 phase-31 2*pad_t 與 reference 不同」
改為「production (front-only) == causal reference（mismatches 0）；phase-31 的 2*pad_t 會差 12 cases（documented）」。
其它 49 個 check 不變（for_each_1d cap、reflect_coord、planners、gn contract max_err 5.6e-8）。

**`p32_host_harness`（CPU stub、真 ckpt）**：17×16×16 → `moments[48,5,1,1]` ms 18,785（non-ASAN）、finite、
absmax 10.3647、**relL2 8.77e-7 vs torch oracle**（`/tmp/p32_out_17x16_torch.json`）、violations 0、untracked 13（advisory）、
launches 173、total WI 9,808,640、max_global 98,304、over 98,304 = 0。

**`p32_chunk_probe`（front-only 修正後）**：

| shape | out | conv | gn | res | total launches | total WI | max_global | over_cap |
|---|---|---|---|---|---|---|---|---|
| 1×16×16 | [48,1,1,1] | 34 | 50 | 12 | 96 | 626,560 | 32,768 | 0 |
| 17×16×16 | [48,5,1,1] | 70 | 77 | 26 | 173 | 9,804,672 | 98,304 | 0 |
| 17×32×32 | [48,5,2,2] | 209 | 180 | 80 | **469** | 39,195,936 | 98,304 | 0 |
| 17×64×64 | [48,5,4,4] | 761 | 590 | 294 | **1,645** | 156,760,992 | 98,304 | 0 |

**`shape_probe`**：17×16→[48,5,1,1]（max_wi 557,056）、17×32→[48,5,2,2]（2,228,224）、17×64→[48,5,4,4]（8,912,896）；
layers=46。`channels_consistent=NO` 是 probe 的檢查時機誤報（phase 32 已說明；它在 conv1 之後才檢查 nin_shortcut），
不是 bug（實際 weight in_ch 相符，harness/oracle 對得上）。

---

## 3. 逐層除錯（P33_DBG_ABS）與 GPU-vs-CPU

- 在 `encode_tile_moments_device`（module）與 `p32_host_harness` 加 `P33_DBG_ABS=1` 的 absmax 印點
  （dev→host 拷貝，pinned staging；env 未設 = no-op）。1×16×16 的逐層值：first divergence 先出現在
  `down.0.downsample`（修 1.3 後吻合）；再出現在 `down.1.block.0.nin`（修 1.4 後吻合）；之後全部一致。
- 單 op GPU vs CPU stub（`p33_op_parity.cpp`，真 kernel launcher）：conv（C4, 2×4×4, k3 front2 sp1）relL2 **1.87e-7**；
  GN（C64 T2 4×4）out relL2 **1.28e-7**、stats **3.93e-8**→ 分歧不在 kernel 本身，而是上面的 3 個 layer-級 bug。
- 修後 1×16×16 raw-unnorm GPU **relL2 1.80e-6** vs torch oracle；10.4699 absmax == oracle 10.4699。

---

## 4. Gated 小 shape GPU 矩陣（strict safety）

**安全閘門**：`run_gated_p33.sh`（timeout + pre/post：xpu-smi util/mem/power、uptime、zombie、owner healthy、
dmesg `Engine reset`+Oops）；**一次一個 GPU process、單一 in-order queue、單一 handle**；reset 增加 → rc 99 停手、
zombie → rc 98 停手。每次 run 之間另確認 B70 狀態（uptime/reset count/GPU idle）。**不跑 F16、不跑 decoder/TE/其他模組**。
初始 B70 baseline：uptime 1 day 12:31、resets 26（最後 127443 是 phase-31）、Oops 0、GPU 0%/228 MiB、zombie 0、healthy 3。

| # | shape | 模式 | build | out | finite | reps determinism | relL2 vs torch oracle | wall ms | reset dmesg | rc |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 17×16×16 | encode_video_f32 (normalized wrapper) | scalar | [24,2,1,1] | yes | 2 reps bit-identical absmax 1.412470 | n/a | 128.4 / 124.6 | 26→26 | 0 |
| 2 | 17×16×16 | raw-unnorm, 2 reps | scalar | [48,5,1,1] | yes | 2 reps bit-identical absmax 10.364731 | **8.58e-7** (maxabs 1.38e-5) | 126.4 / 123.7 | 26→26 | 0 |
| 3 | 17×16×16 | raw-unnorm, 2 reps | oneDNN | [48,5,1,1] | yes | 2 reps bit-identical absmax 10.364737 | **3.01e-6** (4.91e-5) | 227.9 cold / 23 | 26→26 | 0 |
| 4 | 1×16×16 | raw-unnorm, 1 rep | scalar | [48,1,1,1] | yes | — | **1.80e-6** (2.19e-5) | 29.1 | 26→26 | 0 |
| 5 | 17×32×32 | raw-unnorm, 2 reps | scalar | [48,5,2,2] | yes | 2 reps bit-identical absmax 9.542343 | **1.46e-6** (3.81e-5) | 381.6 / 377.4 | 26→26 | 0 |
| 6 | 17×32×32 | raw-unnorm, 2 reps | oneDNN | [48,5,2,2] | yes | 2 reps bit-identical absmax 9.542335 | **2.88e-6** (6.39e-5) | 265.1 cold / 30 | 26→26 | 0 |
| 7 | 17×64×64 | raw-unnorm, 2 reps | scalar | [48,5,4,4] | yes | 2 reps bit-identical absmax 11.454880 | **8.04e-7** (2.19e-5) | 1,368.5 / 1,362.8 | 26→26 | 0 |
| 8 | 17×64×64 | raw-unnorm, 2 reps | oneDNN | [48,5,4,4] | yes | 2 reps bit-identical absmax 11.454877 | **2.33e-6** (6.39e-5) | 335.3 cold / 71 | 26→26 | 0 |

- 每列都經 `run_gated_p33.sh`（output/pre/post 存 `samples/p33_video_encode_gate/logs/p33_logs_b70/<build>_<shape>/`）；
  `p33_logs_b70/smoke_video_encode_p33_{scalar,onednn}_{output,pre,post}.txt` 是最後一次以 base OUTDIR 跑的同名檔（= 17×64 的第一次 run），
  `video_f32_17x16x16/` 是 `encode_video_f32` wrapper gate；per-shape 目錄是每個 (build,shape) 的最終 gate 記錄。
- VRAM（xpu-smi GPU Memory Used）：228–415 MiB；peak 601 MiB（oneDNN 17×16×16 第一次 gate 的瞬態）；
  plan_memory_bytes(17,256,256)=1,338,946,624 bytes 只是估算（實際上小 shape 不需要）。**無 OOM、無 overcommit**。
- GPU util：每次 pre 0%、post 0%（回到 idle）；power 59 W → 59–94 W → 59 W。
- torch oracle：`samples/p32_video_encode_static/scripts/p32_oracle.py`（CPU torch，owner `.venv-xpu/bin/python`
  唯讀）；17×16 用 phase-32 的 json，17×32 / 17×64 本階段跑（0.5 s / 1.25 s）。
- **gold parity 註**：這裡的 "parity" 是「同 ckpt、同確定性 input 的 CPU torch oracle（p32_oracle.py）」——
  不是 ComfyUI 的 `p14_gold.py`（需要 ≥32×32 latent 才能過 reflect pad；見 §6）。

**17×64×64 是 phase 31 hang 的原形狀**（scalar：timeout 45 s → 127443 reset；oneDNN：timeout → coredump/126xxx）：
本階段 17×64×64 scalar 1.37 s、oneDNN 71 ms warm（cold 335 ms），**都沒有任何 reset**。

---

## 5. hang 根因判讀（phase 32 的候選 → 現在）

- Phase 32 的候選：USM 位址/頁表/碎片化、oneDNN scratchpad、pad_t 工作量放大。本階段帶來的證據：
  - **修 1.4（`in_ch=cur_c`）→ nin_shortcut 的 weight 越界讀 ~128 KiB**：phase-31 的 scalar 與 oneDNN 兩個
    路徑都錯（oneDNN 的 w_md 用 `IC=cur_c` → 讀過 weight buffer 尾端）。越界讀落在 weight USM 配置之外 →
    可能踩到 未 mapped 的 4 KiB 頁 → dmesg 的 **單一 0xEAAB54264000 位址、FaultLevel 0、ccs、重複 83 次** 型樣
    （每 work-item 迴圈重覆讀到同一個未 mapped 頁）→ job timeout → xe engine reset。**最可信**。
  - **修 1.1（pad_t）**：phase-31 chain 的 caller `ot` 比 kernel `out_t` 大 2 → 多配 2 frame buffer（不是 OOB），
    但 **43 tokens 的時間鏈** 讓 activation 總量、launch 數、WI 都放大（shape probe 舊表：17×64 2,722 launches、
    262 M WI vs 修後 1,645 / 157 M）→ 把時間拉長到 timeout 級，也讓 USM 配置變大（也許促成 fragmentation）。
    修後 17×64 oneDNN 71 ms、scalar 1.37 s。
  - **修 1.3（downsample pad）**：只影響數值（dims 相同），不是 hang 原因；修後 parity 才對得上。
  - **修 1.2（oneDNN scratchpad）**：解非決定性（run-to-run），不是 hang 原因。
- 所以「USM 位址候選」更具體：**不是「某個 kernel 捕獲不是 device USM 的 pointer」**（靜態 grep + harness 都對），
  而是 **device USM 的 weight 配置被 OOB 讀（in_ch 錯）**。修後所有形狀（含 17×64×64）通過且 0 reset。
- 殘留不確定性：本階段沒有把 phase-31 的舊 binary 拿來重現（避免再 reset），所以「哪一個 bug 單獨足以造成
  reset」未做 A/B；但 4 個 fix 合起來使 hang 形狀全數乾淨通過，且 1.4 的越界讀與 fault 型樣相符。

---

## 6. 限制 / 未做 / 下一步

1. **沒有**跑 17×128×128 / 256×256 / 512×768（時間與安全預算；phase-31 的「所有 buffer 活到 forward 結束」
   沒有 per-layer free → 大 shape 的 VRAM 會爆；要搬 phase-14 的 `free_ptr` 才能跑 512×768，見 §7）。
2. **沒有**跑 ComfyUI `p14_gold.py` gold parity（需 ≥32×32=latent 2×2 才過 reflect pad）；本階段的 parity 是
   同 ckpt/同 input 的 CPU torch oracle（p32_oracle.py），relL2 8e-7–3e-6 → 數值正確性強。gold parity 留 Phase 34。
3. **沒有**做 SPIR-V 工具 audit（icpx compile-only 全過；module 無 nd_range/SLM）。沒有 ASAN/UBSAN 版重跑
   （phase-32 已做，本階段沒改 kernel body 的索引算式；但改了 pad/kernel args → 建議 Phase 34 在 17×16×16 上補一次 ASAN）。
4. **沒有**搬 phase-14 的 per-layer free、沒有加 `launch_add` fallback 尺寸檢查、沒有把 `norm_in` 改成 pinned staging
   （非阻斷；功能 OK）。
5. **沒有**改 owner venv / `~/h3-intel` / 系統套件；沒停/重啟 owner 容器；沒 reboot/poweroff。
6. **沒有**跑 F16 GPU、decoder、TE、audio、大模型。
7. B70 上 `/tmp/xuan-xpu-p33`、`/tmp/p33build`（binaries：smoke scalar/onednn、p33_host_harness、p33_pad_tests、
   p32_bounds_tests、chunk_probe、shape_probe、op_parity）、`/tmp/p33_logs_b70`、`/tmp/p33_*.json` **保留**供核對；
   要清：`ssh b70 'rm -rf /tmp/xuan-xpu-p33 /tmp/p33build /tmp/p33_logs_b70 /tmp/p33_*.json /tmp/p33_out_*.json'`
   （`/tmp/xuan-xpu-p32` 與 `/tmp/p32_*` 是 phase 32 留的，也在）。**沒有 commit**。

**下一步（Phase 34 建議）**
- **gold parity**：用 p14_gold.py（owner ComfyUI，唯讀）在 17×32×32（latent 2×2）/17×64×64 比對
  （本階段 torch oracle 已 relL2 1e-6 級 → 預期 gold 也在 1e-4 內；gold 需 ≥32×32）。
- **大 shape**：先搬 phase-14 的 per-layer `free_ptr`（VRAM）→ 17×128×128（timeout 300 s）→ 256×256（600 s）→
  512×768；每一步 gated one-at-a-time、pre/post reset。
- **保留**：phase-32 的 static audit（CPU stub）之後可以再把 ANSAN/UBSAN 跑一次（kernel args 改了）。
- **audio fast-path、TE 效能/mmap、standalone pipeline** 未動（不在本階段範圍）。

---

## 7. 交付物

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE33.md` | 本報告 |
| `xpu/phase33/work/xpu-video-vae-encode/` | phase-32 snapshot 的 copy，套用 4 個修正後的 module（src/）+ tests（`p33_pad_scratchpad_tests.cpp` 新增、`p32_bounds_tests.cpp`/`p32_host_harness.cpp`/`p32_chunk_probe.cpp`/`shape_probe.cpp` 更新 front-only、`tests/cpu_sycl/sycl/sycl.hpp` 加 `gpu_selector_v`/`property::queue::in_order` shim） |
| `xpu/phase33/patches/p33_video_vae_encode_pad_scratchpad_fixes.patch` | 882 行、8 檔（2 src + 6 tests）；對 phase32 snapshot `git apply --check -p1` PASS；套用後與 phase33 樹 `diff -r` IDENTICAL |
| `samples/p33_video_encode_gate/scripts/smoke_video_encode_p33.cpp` | gated GPU smoke driver（`--raw` / `--raw-unnorm` / `--oracle-input` / `--reps` / `--out` / `--seed`；列印 out shape、absmax、finite、rep-vs-rep relL2） |
| `samples/p33_video_encode_gate/scripts/run_gated_p33.sh` | 安全閘門（timeout、pre/post xpu-smi/uptime/zombie/healthy/dmesg reset+oops、rc 99/98 停手） |
| `samples/p33_video_encode_gate/scripts/p33_op_parity.cpp` | 單 op（conv/GN）GPU-vs-CPU stub parity 探針（除錯用） |
| `samples/p33_video_encode_gate/scripts/p33_compare.py` | GPU raw bin vs torch oracle json 的 relL2/maxabs |
| `samples/p33_video_encode_gate/scripts/tests/` | p33 tests 副本（見上） |
| `samples/p33_video_encode_gate/logs/SUMMARY_p33_gate.txt` | GPU gate 矩陣與數字 |
| `samples/p33_video_encode_gate/logs/p33_logs_b70/` | 各 gate 的 output/pre/post（scalar/onednn × 17×16/17×32/17×64、video_f32_17x16x16、op_parity） |
| `samples/p33_video_encode_gate/logs/parity/` | GPU raw bins（scalar/onednn × 17×16/32/64、1×16）、torch oracle json（17×16 p32、17×32/17×64 p33） |
| `samples/p33_video_encode_gate/logs/icpx_compile_audit.txt` | icpx -fsycl compile-only 與 CPU 測試摘要 |
| `samples/p33_video_encode_gate/logs/cpu_tests_b70.log` | p33_pad_tests / p32_bounds_tests / chunk_probe 輸出 |
| `samples/p33_video_encode_gate/logs/b70_state_end.txt` | B70 結束狀態（uptime/reset 26/oops 0/GPU 0%/zombie 0/healthy 3） |

## 8. 一句話

**修掉 phase-31 樹的 pad_t `2*pad_t`（改 front-only）、oneDNN user scratchpad（改 engine-managed），再用 CPU 逐層對照
新找出兩個 phase-16 起的回歸（downsample 空間 pad 應 (0,1,0,1)；conv `in_ch` 必須取 weight shape[1] 而非 mutable
`cur_c` → nin_shortcut 的 weight 越界讀），CPU stub 驗 shape chain（17×16→[48,5,1,1]、17×32→[48,5,2,2]、
17×64→[48,5,4,4]）與 torch relL2 8.8e-7 後，gated 小 shape GPU（17×16×16 → 17×32×32 → 17×64×64，scalar 與
oneDNN 各 2 reps）全部 0 reset、finite、bit-identical、relL2 8e-7–3e-6 vs torch oracle；phase-31 的 17×32×32 /
17×64×64 hang 不再重現，最可信根因是 `in_ch=cur_c` 的 weight 越界讀 + 43-token 時間鏈放大。**
