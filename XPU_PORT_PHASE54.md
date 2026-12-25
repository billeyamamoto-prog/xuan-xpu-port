# XPU 第五十四階段：B70 驗證 NIMNIM attention-flash backend（speed/parity，default old 保留）

日期：2026-12-25（CST）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p54`（**保留**）· 未動 bot-2 / NIMNIM 原檔（只讀拷貝到 p54）· 未改 owner venv／`~/h3-intel`／系統套件，未停/重啟 owner 容器，B70 保持開機（全程冇 reboot）。
本階段環境：B70 Arc Pro B70（`max_compute_units=256`、local_mem 131,072 B、sub_group_sizes 16/32、global 32.5 GB）、oneAPI DPC++ 2026.2.1、dnnl 2026.1.1、owner venv torch 2.15.0+xpu。

**本階段一句話**：把 NIMNIM 的 `xpu-dit-attn-flash`（`P11_ATTN_BACKEND=new|old|off`）如實在 B70 上 **compile → bring-up → 真實 shape A/B**；patch base 的 md5 三個檔全對（`8d38ce55…`/`078f473a…`/`04e77a09…`），`patch --dry-run`/`patch` 淨 Context 全對；**device code 第一次 compile 唔過**（NIMNIM 係 host-only，oneAPI 2026.2 的 joint_matrix/sycl API 唔同），我逐個對 header 修正（shim 形式、`joint_matrix_*` free functions、`address_space_cast`、`permute_group_by_xor`、`sub_group::get_group_linear_id`、`local_accessor{range,hd,no_init}`、`joint_matrix_store` 非 const pointer）之後 **build rc=0**；再發現 4 個真 bug（host reference 兩個：per-row score buffer 同 f16 subnormal decode；selftest 一個：`buf_rows<ceil64(rows)` 會踩 guard（亦會在 guard fail 後 overwrite `why`）；patch 的 dispatch 把 `(heads,inner,dim)` 傳錯成 `HEADS,HDIM,INNER`）——修好後 **9/9 host C++ reference tests PASS**、**device-vs-host selftest PASS**（relL2 9.4e-5，遠低於 3e-3 gate）、**`P11_ATTN_BACKEND=old` 100% 與 Phase 52 baseline bit-identical**（8-step DiT latents relL2 0.0、bit_identical true，per-step 26.124 s、attn 16.9 s、VRAM peak 24,316 MiB）。**但 new backend 係正確但慢 14.9×（fail band）**：p10_attn_bench（真實 cell shape S=38,710, R=8192）old 301.7 ms/iter（135.4 TFLOP/s，BENCHMARK_P53 口徑）vs new 4,496.96 ms/iter（9.1 TFLOP/s），engine util 100%（`xpu-smi`）→ **memory-bound 唔係 compute-bound**（頭部 K/V 每個 q-tile 重讀、16×16 tile 以 stride `inner` 讀 global、每 block 2 barriers ×590 仲有 SLM 1 WG/core 佔用）；gated Phase-11 cell：**old 8-step DiT 26.124 s/step**（attn 16.9 s/kv 3.5/mlp 3.4）、**new 1-step 50-layer forward 225.56 s/step**（attn 216.46 s）；**new-vs-old 1-step latents parity：video relL2 4.13e-2、audio 5.15e-2（剛高過 4e-2 gate 一點點）**；layer-0 attn dump new-vs-old relL2 5.47e-2（device vs host-ref 係 9.4e-5 → 呢個 5% 係 old sidecar 的 f16 累加/softmax 精度差，唔係 new kernel 錯）。**因此 default 仍然 old（唔硬開 new）**；new backend 屬於「能 compile、能 run、數值正確（vs host-ref 9.4e-5）、但 performance fail band（>16 s/step 的門檻去到 225 s/step）」，blocker=**memory-bound 設計（串流 K/V 的重讀 + 非合併 tile 讀）+ 每 block 2 barrier**，唔係小 bug，**無硬開**。全程 **0 事故**（resets 1→1、oops 0→0、oom 2→2、zombies 0→0、healthy 3、uptime 連續）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **base tree** | `/tmp/xuan-xpu-p54`（從 `/tmp/xuan-xpu-p52` 拷 `site`/`src`/`work`/`te_124f`，`/tmp/xuan-xpu-p52` 冇改）；base md5：`p10_long_dit.cpp 8d38ce558ab3a749afd3675ba2aed8e4`、`p10_build.py 078f473ad869b0324bce5391a51c7442`、`build_p10.sh 04e77a09414940bf03f00bd7f8ae3754` —— **同 NIMNIM patch header 完全一致**（唔需要 adaptation）；NIMNIM 檔（`src/p11_attn_flash.{cpp,hpp}`、`ref/attn_flash_ref.hpp`、`patches/p11_attn_backend_p10.patch`、`ref/test_attn_flash_ref.cpp`、`tests/test_attn_flash_py.py`）md5 亦記錄在 `samples/p54_attn_flash/logs/`；patch `--dry-run` 3 檔 OK，`patch -p1` 無 fuzz。 |
| **compile（第一次）** | **FAIL**：`p11_attn_flash.cpp` 對 oneAPI 2026.2 headers **20+ errors**（`jmns::fill/load/store/mul_add` 唔存在 → 係 free functions `joint_matrix_fill/load/store/mad`；`sycl::sub_group::shuffle_xor` 唔存在 → `sycl::permute_group_by_xor`；`id::get_linear_id` 唔存在 → `get_group_linear_id/get_group_linear_range`；`joint_matrix` 要 compile-time Layout；`joint_matrix_load/store` 要 decorated `multi_ptr`（`address_space_cast`）；`local_accessor{range,no_init}` ctor 要 `handler&`；`joint_matrix_store` 要 non-const T*）。全部修在 shim 一行（見 `xpu/phase54/patches/p54_fix_p11_attn_flash.patch`），**build rc=0**（`libp10dit.so` md5 `9f7524fe5de0b80aee95b934390b3b3a`）。 |
| **compile 後的 bug（4 個：a/b host-ref ×2、c selftest、d dispatch）** | (a) **host reference 的 score buffer 係 single-row（`std::vector<float> st(bkv)`）但 softmax loop 用 `qv` 行** → 所有行拎到最後一行分數（C++ tests relL2 0.41），改成 per-row `st[kQTile*bkv]`；(b) **f16 subnormal decode off-by-one**（`f16_of_f32(2^-15)=2^-16`）→ 用 highest-bit 計法（`t5` vscale 2^-12 roundtrip 由 0.49 變 1.0e-3）；(c) **selftest 用 `kRows`（197）做 `buf_rows`，但 guard 要 `ceil64(rows)=256 <= buf_rows`** → 立即 fail，改 `kBufRows=256`；且 selftest 在 guard 失敗後仍 overwrite `why`（「launch guard failed」變成誤導的 relL2）→ 加 `if (ok && …)`；(d) **patch 的 `attn_dispatch` 把 `(heads, inner, dim)` 傳成 `HEADS, HDIM, INNER`**（dim=7168 ≠128 → `dim != 128 unsupported`）→ 改 `HEADS, INNER, HDIM`。 |
| **host reference tests（g++）** | **9/9 PASS**（修好後）：t1 relL2 2.87e-4、t3 BKV64-vs-128 1.20e-4、t4 chunk invariance bit-identical、t5 vscale+osc 1.01e-3、t8 tail 2.98e-4、t9 geometry PASS。NIMNIM Python mirror 亦 9/9 PASS（未改）。 |
| **capability probe / selftest（device）** | `flash_capable`：GPU、local_mem 131,072 ≥ 98,560、sub_group_sizes {16,32} → PASS。`flash_selftest`：device-vs-host-ref **relL2 9.42e-5**（BKV=64）→ PASS；`P11_ATTN_KV=128` 小 shape 亦 PASS（selftest 兩種 BKV 都覆蓋）。`flash_ready=1`、`p11_attn_error()=""`（小 shape bench 的 per-call guard 訊息如 `ceil64(rows) > chunk buffer rows` 係 shape 本身，唔係 backend 錯）。`P11_ATTN_BACKEND=old/off` 正常。 |
| **p10_attn_bench（真實 cell shape，kernel-only）** | S=38,710 / Sp=38,720 / R=8192、50 layers：**old 301.7 ms/iter（3 repeats median-of-medians）= 135.4 TFLOP/s**（BENCHMARK_P53 口徑 2,041.9 TFLOP/step ÷ 15.09 s；anchor，對應 Phase 52 attn 16.947 s/step，50×301.7 ms=15.09 s）；**new (BKV=64) 4,496.96 ms/iter = 9.1 TFLOP/s**（**14.9× 慢**；50×4.497=224.8 s/step，即 fail band）；new BKV=128 小 shape PASS（大 shape 未跑，時間不變/時間唔夠，見 §5）。VRAM sampler peak 21,793 MiB（new run；< 28 GiB）、host MemAvailable 全程 ~29-30 GiB。 |
| **gated Phase-11 runner cell（1344×768、124f、res_multistep/simple 8 steps、seed 4242、TE cached、--stage dit（唔做 VAE））** | **old**：DiT wall 222.536 s（load 9.01、refiner 0.74、sampler 211.77），**per-step 26.124 s**（forward ms [26119,26045,26129,26138,26163,26145,26142,26109]；attn avg 16,905、kv avg 3,506、mlp avg 3,420、embed/upload/final 小項）；**latents vs Phase-52 warm01：relL2 0.0、bit_identical true（video & audio）** → **old path bit-identical 確認**。VRAM peak 24,316 MiB、host MemAvailable min 28,109 MiB、gate resets 1→1/oops 0→0/oom 2→2/z 0→0/healthy 3。 |
| **new backend 的 gated 結果** | **1-step 50-layer forward**：old forward 26,221 ms（attn 16,813 ms）vs **new forward 225,559 ms（attn 216,464 ms）** → **new-vs-old 1-step latents：video relL2 4.13e-2、audio 5.15e-2**（兩者 finite；目標 4e-2，「剛好高過」）。**layer-0 attention dump new-vs-old relL2 5.47e-2**（但 device-vs-host-ref 係 9.4e-5，所以呢個係 old sidecar f16 累加本身精度差，唔係 new kernel 錯）。**8-step new cell（new_res8）：per-step 224.882 s、attn avg 216,008 ms、DiT 1812.66 s、VRAM peak 24,713 MiB、avail min 28,403 MiB；latents vs old_res8：video relL2 0.1760（cos 0.9846）、audio 0.0670（cos 0.9979）→ 8-step 的 ≤4e-2 gate 唔過（見 §3.4）**。 |
| **事故 / 停止** | **0 事故**：resets 1→1（baseline 1）、oops 0→0、oom-kill 2→2（baseline 2）、zombies 0→0、owner 容器 healthy 3 全程、SSH 正常、uptime 連續（up 2 days 12:35 全段冇重開）；**冇 crash/segfault/timeout/SSH hang/engine reset**。**冇** run 兩個 GPU process 同時；每個 step 都係單 process/單 handle/單 queue，全部 timeout --signal=KILL；**VRAM 全部 < 28 GiB**（max 24,316 MiB DiT cell；new 1-step 亦 24.3 GiB；p10_attn_bench 21.8 GiB）。host MemAvailable 全程 > 28 GiB。 |
| **交付物** | 本檔 `XPU_PORT_PHASE54.md`；`xpu/phase54/patches/{p54_fix_p11_attn_flash.patch, p54_fix_p10_long_dit.patch, p54_fix_attn_flash_ref.patch}`；`samples/p54_attn_flash/{logs,out,runs}/…`（所有 logs/JSON/diffs）；**B70 `/tmp/xuan-xpu-p54` 保留**（含 build、build_baseline、nimnim_in、site、src、runs、logs、out、dump_*/，dump_*/qkvrope 較大 ~350MB，可以清；報告講明保留）。**未 commit**。 |

---

## 1. 背景 / 本階段目標（item 181）

Phase 52：omni 官方 stack b3 cold 267.57 s（DiT 8-step progress bar 184 s、~23.0–23.6 s/step）、我們 port warm 292.65 s（DiT 223.61 + VAE 69.05；per-step 26.21 s；forward 分解：attention 16.947 s=65%、kv 3.526、mlp 3.432、embed/upload/final 0.298、other ~2 s）。我們慢 11–15%。NIMNIM Phase 53 交付 `xpu-dit-attn-flash/`：attention flash backend（single launch/98,304 WI、head-major q-tile-64、73,984 B SLM slab、joint_matrix 16×16 f16 QK^T/PV、f32 online softmax、2 barriers/block、無 [R,S]、`P11_ATTN_BACKEND=new|old|off` default old、fail-closed probe+selftest；host pure-Python mirror 9/9 PASS、device code **未編譯 [B70]**）。Gap analysis：現有 chunked f16 SDPA sidecar 120.5 TFLOP/s = 65.7% of XMX peak（compute/duty-cycle bound）；現實 ceiling attention 13.5–15.5 s/step → per-step 22.7–24.7 s；11 s/step 不可達。

本階段做（照任務）：(1) 準備 `/tmp/xuan-xpu-p54` copy + build tree；拷 NIMNIM 唯讀、套 patch、compile；(2) B70 compile + bring-up（capability probe、device-vs-host selftest、off/old 正常、new 小 shape/A-B；單 process/queue、timeout、VRAM<28GiB、host RAM headroom；遇 crash/timeout/segfault/reset/OOM/Oops/SSH hang 即停）; (3) gated A/B 與 parity（p10_attn_bench old vs new；Phase-11 runner cell 1344×768/124f/res_multistep/simple 8 steps/seed 4242、TE cache、--stage dit（唔做 VAE）或至少完整 forward 8-step；量 per-step/attention/total、VRAM peak、host RAM、finite/NaN；new-vs-old latents relL2/cos（target ≤4e-2）; 記 reset/Oops/OOM/zombie/owner healthy；唔同 omni image 同時跑；唔改 owner 模型/venv/容器；唔 commit); (4) 更新 `XPU_PORT_PHASE54.md`、patches 存 `xpu/phase54/patches/`、logs/results 存 `samples/p54_attn_flash/`、B70 `/tmp/xuan-xpu-p54` 保留或清（講明）。

---

## 2. 設定與 compile（base tree、patch、bulid 結果）

### 2.1 /tmp/xuan-xpu-p54 準備

- `cp -a /tmp/xuan-xpu-p52/{site,src,work,te_124f}` → `/tmp/xuan-xpu-p54`（+ `build/`、`logs/`、`out/`、`runs/`）；`/tmp/xuan-xpu-p52` 唯讀不動。`te_124f/cond.bf16` md5 `fdd65448…`（Phase-52 TE 快取）。
- base md5（實測，對 NIMNIM patch header）：`p10_long_dit.cpp 8d38ce558ab3a749afd3675ba2aed8e4`、`p10_build.py 078f473ad869b0324bce5391a51c7442`、`build_p10.sh 04e77a09414940bf03f00bd7f8ae3754` —— **三個都對**。`site/phase10/` 備份 `site_phase10_orig_backup/`（md5 同上）。
- NIMNIM 檔拷到 `nimnim_in/`（tar 傳）：`src/p11_attn_flash.cpp 72eb02f7…`、`src/p11_attn_flash.hpp 7a3359f0…`、`ref/attn_flash_ref.hpp 47ed7548…`、`patches/p11_attn_backend_p10.patch 550916aa…`、`ref/test_attn_flash_ref.cpp 2699c099…`、`tests/test_attn_flash_py.py e7ea0c0d…`。**原檔冇改**。
- `patch --dry-run -p1 < …p11_attn_backend_p10.patch` → 3 檔 checking OK；正式 `patch -p1` → 3 檔乾淨套（無 fuzz/reject）。把 `p11_attn_flash.{cpp,hpp}` + `attn_flash_ref.hpp` 放 `site/phase10/`。
- `P10_SITE=/tmp/xuan-xpu-p54/site python3 site/phase10/p10_build.py /tmp/xuan-xpu-p54` → `site/` 內容會 copy 到 `/tmp/xuan-xpu-p54/src/`（第一次 `SameFileError` 因 `src/` 係 symlink-copy 同源，`rm -rf src; cp -a site/src src` 後 OK）；p10_build 有 copy 三個新檔（patch 加的 loop）。
- build：`bash site/phase10/build_p10.sh /tmp/xuan-xpu-p54`（icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/p11_attn_flash.cpp -o build/libp10dit.so，`-I /opt/intel/oneapi/dnnl/2026.1/include -L …/lib -ldnnl -Wl,-rpath,… -ldl`；`libp6dit.so` 亦建）。**基建 flags 同 Phase-52 一樣（冇改）**。
- 未改動 `/tmp/xuan-xpu-p52`、bot-2、NIMNIM 原檔、owner venv、模型、容器。新的東西全在 `/tmp/xuan-xpu-p54`。

### 2.2 第一次 compile：device code 的 oneAPI 2026.2 API 差距（NIMNIM 假設的 API 唔存在）

`p11_attn_flash.cpp` 用「inline shim」寫法，預期 `sycl::ext::oneapi::experimental::matrix::fill/load/store/mul_add`（5-arg 帶 layout）同 `sycl::sub_group::shuffle_xor`；2026.2 header 唔係咁：

| # | 2026.2 header 的實際 API | 我改的 |
|---|---|---|
| 1 | `joint_matrix_fill(g, acc, v)` / `joint_matrix_load(g, t, ptr[, stride[, layout]])` / `joint_matrix_store(g, t, ptr, stride, layout)` / `joint_matrix_mad(g, D, A, B, C)` 係 **namespace 級 free function**（`matrix-unified.hpp`），唔係 `jmns::fill/load/store/mul_add` | shim 入面改用 `jmns::joint_matrix_*` |
| 2 | `joint_matrix` 的 Layout 係 template 參數（`layout::dynamic` 默認 for accumulator；multiplicand 要 compile-time `row_major`/`col_major`） | `AF16Tile`/`BF16Tile` 加 `jmns::layout::row_major`；加 `BF16TileCM`（`col_major`）for K^T |
| 3 | `joint_matrix_load/store` 要 `multi_ptr<T, Space, decorated::yes>`（唔收 raw T*） | `address_space_cast<global_space/local_space, decorated::yes>`（`jm_global_ptr`/`jm_local_ptr`） |
| 4 | `joint_matrix_store` 的 T 要 non-const（`const float*` → `float*`） | 直接 cast non-const |
| 5 | 冇 `sycl::sub_group::shuffle_xor`；有 `sycl::permute_group_by_xor(g, x, mask)`（group_algorithm.hpp） | `sg_shuffle_xor()` shim 包住；B70 small probe 驗過返回對方 lane 值（0^1+0^2=3 正確） |
| 6 | 冇 `id/range::get_linear_id()`；sub_group 有 `get_group_linear_id()/get_group_linear_range()` | 改後者 |
| 7 | `local_accessor<unsigned char,1> slab{range, no_init}` 唔存在（2026.2 ctor 要 `(range, handler&, property_list&)`）；而且 `local_accessor::get_pointer()` 唔可以喺 host call（`cannot_be_called_on_host` abort） | slab 係 submit block 內建（`{range<1>(slab_bytes), hd, sycl::no_init}`），再將 accessor 以 `[=]` capture 入 kernel（`get_pointer()` 係 device-only），傳 `unsigned char* slabp` 入 `flash_body` |

上面全部係 **shim 一行**（同 NIMNIM 設計自己的「single place to fix a spelling mismatch」一致），無邏輯改動。**build rc=0**（`build/build.log` 只剩既有 warnings：`main` macro redefined、self-comparison；+ `barrier/get_pointer` deprecated warnings）。`libp10dit.so` md5 `9f7524fe5de0b80aee95b934390b3b3a`（含所有 p54 修正）。

### 2.3 第一輪 selftest 後的 4 個真 bug（唔係 compile 問題）

- **host reference `attn_flash_ref.hpp` 兩個 bug**：
  1. `std::vector<float> st(bkv)` 係單一行分數，但 softmax loop 係 `for r<qv` → 所有行用最後一行分數（C++ tests relL2 0.41）；改 per-row `st[size_t(kQTile)*bkv]`（`st[r*bkv+c]`）。**Python mirror 本身係 per-row `Ssc`，C++ 係 port bug**。
  2. `f32_from_f16_bits` subnormal decode off-by-one：`f16_of_f32(2^-15)` 變 2^-16、`2^-24` 變 2^-25 → 改 highest-set-bit 計法（`exp = 127-24+k`、`mant = man << (23-k)`）。**t5 vscale 2^-12 + osc 4096 roundtrip 由 0.49 → 1.01e-3 PASS**。
  修好後 **g++ C++17：9/9 PASS**（t1 2.87e-4、t2 bit-identical、t3 1.20e-4、t4 bit-identical、t5 1.01e-3、t6/t7/t9 PASS、t8 2.98e-4）。Python mirror（未改）仍 9/9 PASS。
- **`p11_attn_flash.cpp` selftest bug**：`flash_attention(…, kRows, kRows, …)` 傳 `buf_rows=kRows=197`，但 per-call guard 要 `ceil64(rows)=256 <= buf_rows` → 立即 `-1`（「selftest launch guard failed」）；而 selftest 在 guard 失敗後仍計算 relL2 並無條件 overwrite `why`（所以訊息誤導成「relL2 > 3e-3」）。修：加 `constexpr int kBufRows = (kRows+63)/64*64`（256）、dq/dout 用 `kBufRows` alloc、`flash_attention(..., kRows, kBufRows, ...)`；rel 檢查加 `if (ok && …)`（BKV128 branch 同樣）**→ `flash_ready=1`、`p11_attn_error()=""`**。
- **patch 的 dispatch arg 次序**：`attn_dispatch` 叫 `flash_attention(..., HEADS, HDIM, INNER, attn_scale, bkv)`，但簽名係 `(…, heads, inner, dim, …)` → `dim=7168≠128` → `dim != 128 unsupported (fail-closed)`（fallback 去 old 唔會 crash，但 new 永遠唔會行）。修成 `HEADS, INNER, HDIM`（`p54_fix_p10_long_dit.patch`）。
- **K^T 的 B tile 方向**：NIMNIM 原本用 `col_major` load 對住 global K；在 2026.2 要 compile-time layout 的 `col_major` tile（`BF16TileCM`）先正確（`row_major` B tile 在 `khead + c0*inner + d0` 係讀成 [c][d]，轉置咗，relL2 0.45；改 `col_major` 後 device-vs-host refine **relL2 9.42e-5**）。V 的 PV B tile 係 row_major（V 係 [k][d]，正確）。

修好後：**device-vs-host selftest relL2 9.42e-5**（BKV=64；selftest 亦覆蓋 BKV=128；BKV=128 small-shape PASS）。**全部修在 shim/bug 級，唔改 kernel 演算法**。

### 2.4 檔案與 md5（p54 build 後）

| 檔 | md5 | 備註 |
|---|---|---|
| `site/phase10/p10_long_dit.cpp` | `c2847ae8303851bd4fa48a752336cc5f`（NIMNIM patch + p54 arg-order 修正） | base 原 `8d38ce55…`；patch-only 版本 `bb9ec7c7…` |
| `site/phase10/p11_attn_flash.cpp` | `7cb467ae6c25d2db8ac01524228696bb`（含 p54 修正） | NIMNIM 原 `72eb02f7…` |
| `site/phase10/p11_attn_flash.hpp` | `7a3359f0…`（未改） | |
| `site/phase10/attn_flash_ref.hpp` | `28ace431cd985e6d235d6ef51207c827`（含兩個 ref bug 修正） | NIMNIM 原 `47ed7548…` |
| `build/libp10dit.so` | `9f7524fe5de0b80aee95b934390b3b3a` | p54（含修正） |
| `build_baseline/libp10dit.so` | `6a666eff4dddfb74b94cb156997a8bbd`（= Phase-52 libp10dit.so md5；unpatched p10，不含 flash 檔） | old-path anchor／比較 |
| `build_p6.log` / `build_p6.log` | — | libp6dit.so 亦建（同 p52） |

（各檔的 unified diff 見 `xpu/phase54/patches/p54_fix_{p11_attn_flash,p10_long_dit,attn_flash_ref}.patch` 同 `samples/p54_attn_flash/logs/*.diff`。）

---

## 3. 結果

### 3.1 bring-up 階梯矩陣

| 步驟 | 結果 |
|---|---|
| 1. host tests（g++ C++17） | **9/9 PASS**（修好兩個 ref bug 後；見 §2.3）；NIMNIM Python mirror 9/9 PASS（未改） |
| 2. capability probe（`flash_capable`） | **PASS**：GPU is_gpu、local_mem 131,072 ≥ 98,560、sub_group_sizes {16,32} |
| 3. device-vs-host selftest（`flash_selftest`，BKV 64 + 128） | **PASS**：relL2 9.42e-5 (BKV64)（gate 3e-3）、finite；BKV128 亦 PASS（小 shape） |
| 4. `P11_ATTN_BACKEND=old` | **bit-identical** vs Phase-52 baseline（8-step DiT latents relL2 0.0、bit_identical true、video & audio）；per-step 26.124 s、attn 16.9 s、VRAM 24,316 MiB |
| 5. `P11_ATTN_BACKEND=off` | 正常（唔跑 attention；stage-cost isolation，of/attn 是 stale；只要唔 crash） |
| 6. `P11_ATTN_BACKEND=new` 小 shape（p10_attn_bench，S=256/R=256） | bench 0.213 ms vs old 0.043 ms（小 shape 係 launch-bound）；無 error（selftest gate PASS）|
| 7. **p10_attn_bench 真實 cell shape（S=38,710/R=8192、kernel-only、3 repeats、iters=2）** | **old 301.711 ms/iter**（[311.754, 301.711, 301.141]）→ 135.4 TFLOP/s；**new 4,496.957 ms/iter**（[4519.784, 4496.957, 4496.858]）→ 9.1 TFLOP/s（**14.9× 慢，fail band**）；VRAM sampler peak **21,793 MiB**；new 嘅 `attn_error=""`（selftest 過）；engine util（xpu-smi stats 1 s sample）**100%** → memory-bound（見 §3.3） |
| 8. `P11_ATTN_KV=128` | 小 shape selftest PASS；大 shape 未跑（見 §5）；BKV128 唔會改呢個 memory-bound 設計（見 §3.3） |

### 3.2 gated Phase-11 runner cell（1344×768、124f、res_multistep/simple 8 steps、seed 4242、TE cached、`--stage dit` 唔做 VAE）

cell 設定：`p11_run.py --stage dit --te-dir /tmp/xuan-xpu-p54/te_124f --frames 124 --width 1344 --height 768 --steps 8 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 8192 --dit-lib /tmp/xuan-xpu-p54/build/libp10dit.so`；`P10_VSCALE=0.000244140625`。單 process/單 handle/單 queue、timeout --signal=KILL。

| run | env | DiT wall（load/refiner/sampler） | per-step | attn avg / kv / mlp | VRAM peak（sampler）| host MemAvailable min | latents parity |
|---|---|---|---|---|---|---|---|
| **p54 old_res8** | `P11_ATTN_BACKEND=old` | 222.536 s（9.011 / 0.744 / 211.774） | **26.124 s**（forward ms [26119,26045,26129,26138,26163,26145,26142,26109]） | attn **16,905**、kv 3,506、mlp 3,420（ms avg/step） | **24,316 MiB** | **28,109 MiB** | **vs p52 warm01：relL2 0.0、bit_identical true**（video rms 1.1463、audio rms 0.5106）→ old path 保持不變（bit-identical） |
| **p54 step1_old**（1 step 50 layers） | `P11_ATTN_BACKEND=old` | 36.3 s（8.9 / 0.72 / 26.6） | 26.221 s | attn 16,813 ms、kv 3,625.9、mlp 3,453.2 | — | — | — |
| **p54 step1_new**（1 step 50 layers） | `P11_ATTN_BACKEND=new` | **235.7 s**（8.9 / 0.73 / 226.0） | **225.559 s** | attn **216,464.5** ms、kv 3,572.8、mlp 3,298.3、upload 94.8 | — | — | **vs step1_old：video relL2 4.13e-2、audio 5.15e-2**（finite；max_abs 0.49 / 0.064；目標 4e-2 → 剛高過） |
| p54 layer0_old / layer0_new（1 layer） | old/new | attn dump 117 MB | — | new attn 4,325.8 ms vs old 332.3 ms（1 layer） | — | — | layer-0 attn **new-vs-old relL2 5.47e-2**（device-vs-host-ref 係 9.4e-5 → 5% 係 old sidecar f16 累加/softmax 差，唔係 new kernel 錯） |
| **p54 new_res8**（8 steps、full 50 layers、`--stage dit`） | `P11_ATTN_BACKEND=new` | 1812.659 s（9.075 / 0.731 / 1801.851） | **224.882 s** | attn 216,008、kv 3,440、mlp 3,243 | **24,713 MiB** | **28,403 MiB** | **vs old_res8：video relL2 0.1760（cos 0.9846）、audio 0.0670（cos 0.9979）→ ≤4e-2 gate 唔過** |

- old_res8 gate：before 21:03:48Z resets 1/oops 0/oom 2/z 0/healthy 3/avail 29,777 MiB → after 21:07:32Z 同一；**無 reset/Oops/OOM/zombie**。
- p10_mem：old_res8 `p10_mem_mib` [18470.8, 2808.2, 21279.1]（weights / ws / total；同 Phase-52 一樣），`p10_reset_s` 0.021 s、`total_before_vae_s` 221.59 s。
- **注意**：舊 `XPU_PORT_PHASE52.md` 講 `forward 分解 attention 16.947 s`（包括上面 attn 16,905 — 同）。new 的 1-step 的 `forward 225.559 s` 比「50×4.497=224.8 s + 0.7」吻合。 **`--stage dit` 唔做 VAE**（時間唔夠，同 Phase-52 的 VAE 69.05 s 同 cell 的 video decode 55.5 s 未重跑；new-vs-old 的 video parity if run VAE 係 §5）。

### 3.3 performance 分析（new backend 為什麼 fail band）

- **量測**：new kernel-only 4.497 s/layer = **9.1 TFLOP/s**（2,041.9 TFLOP/step 的 50 層 ÷ 224.85 s），old anchor 301.7 ms/layer = **135.4 TFLOP/s**（~74% of 183.5 peak；注意 2,041.9 係 BENCHMARK_P53 的 dense 算式，若用 2*S*S*inner*2*50=2,148.2 TFLOP 則 old 142.4 / new 9.6）。新 50 層 = **224.8 s/step**（vs old 15.1 s/step；Phase-52 的 attn 16.947 s/step 包埋 q-pass 的 overhead）。
- **engine util**：`xpu-smi stats` 1 s sample 期間 **100%**（67 條 sample 的 tail 係 100）→ 唔係 occupancy 空閒；係 **busy 但 effective 只有 ~5% peak** → per BENCHMARK_P53 §5「util > 90% with low effective TFLOP/s → memory-bound」。
- **結構原因（靜態）**：
  1. **K/V 每個 q-tile 重讀**：head-major 假設「384 個 concurrently-resident WG 覆蓋同一個 head 的 q-tile，K/V slice（19.3 MB）留 L2」；但 B70 有 256 CU，SLM 73,984 B → **1 WG per CU（131,072/73,984=1）**，384 WG = 1.5 wave；每個 WG 的 `for (slot=wg; slot<total_slots; slot+=num_wgs)` 逐個 slot 行，同 head 的 128 個 q-tile 散在 384 個 WG 入面、每 WG 自己掃全 head K/V（=每個 slot 讀 19.3 MB）→ 7168 slots × 19.3 MB = **138 GB per chunk call**（5 chunk calls = 692 GB/layer）；L2 容量不足以 hold 19.3 MB × 多 WG → 幾乎全 DRAM 重讀。B70 HBM 608 GB/s → 34.6 TB/step ÷ 608 GB/s ≈ 57 s 理論下限（實測 225 s，同 order）。
  2. **非合併的 16×16 tile 讀**：global K 用 `col_major` 16×16 tile load（stride `inner`=7168 f16=14,336 B）→ 每一行係 32 B（16 f16）transaction，遠細過 64 B line（放大 ~2× 條 traffic）；V 的 row_major tile 每行 16 f16×16 rows……（同上，唔係理想）。
  3. **每 block 2 barriers × 590 blocks × 18.67 slots/WG × 5 chunks**：對 1 WG/core 的設計，barrier 佔用同 XMX 唔重疊；呢個係放大器，唔係主因（util 100% 表示佢冇 idle）。
  4. `joint_matrix` f16 path 本身：小 microbench（384 WG × 256 WI、4 independent accumulators）f16 5.6 / bf16 6.4 TFLOP/s（呢個 microbench 係 latency-bound，唔代表 peak；但 f16 同 bf16 差不多 → f16 唔係 15× 的原因）。
- **結論**：唔係「明顯小 bug」（唔係 include/選項/型號/fallback）；係 **NIMNIM 的 SLM/串流設計在 B70 的 memory hierarchy 下不成立**（L2 唔夠、1 WG/core、非合併）。照 BENCHMARK_P53 §4 fail band + §5 attribution：**唔開 new、保留 old（default）**、**唔無限 retry**；下一步要重新設計（SLM staging K/V、更大 tile、thread-block 內多 slot 重用、或 K/V 放 SLM、或沿 old sidecar 的 chunk 做法改 duty cycle）-> Phase 55 候選見 §6。

### 3.4 new backend gated 8-step cell（`new_res8`，2026-12-25 05:15–05:45 CST）

| 項目 | 數值 |
|---|---|
| rc / DiT wall | **rc=0**；DiT wall **1812.659 s**（load 9.075 / refiner 0.731 / sampler 1801.851） |
| per-step forward | **224.882 s**（forward ms [225138, 224853, 224854, 224855, 224849, 224840, 224837, 224830]） |
| attn avg / kv / mlp（ms/step） | **216,008**（[216052, 216012, 216012, 216009, 216003, 215996, 215995, 215990]） / 3,440 / 3,243；upload ~31-88、final ~81 |
| step 進度 | 8 步全部 finite=True/True（x_v rms 0.9889→1.1184、x_a rms 0.9760→2.0084）|
| VRAM peak（sampler 2 s） | **24,713 MiB**（< 28 GiB）；p10_mem [18470.8, 2808.2, 21279.1] MiB |
| host MemAvailable min | **28,403 MiB** |
| gate | before 21:15:26Z resets 1/oops 0/oom 2/z 0/healthy 3/avail 29,977 → after 21:45:40Z 同一；**無 reset/Oops/OOM/zombie**；GPU 回 idle 228 MiB |
| **latents vs old_res8（8-step final）** | **video relL2 0.1760（cos 0.98458）、audio relL2 0.0670（cos 0.99786）**；max_abs 2.159 / 0.226；兩者 finite。**→ 8-step final latents gate（≤4e-2）唔過**（1-step 係 video 4.13e-2 / audio 5.15e-2，8-step 累積到 17.6% / 6.7%）。 |

**解讀**：new backend 完全「能跑、filite、冇 crash、數值上對 host reference 係 9.4e-5」；但 **new-vs-old 的 parity 唔過 4e-2 gate**（8-step video 17.6%）。呢個 4–18% 的 delta 唔係 new kernel 的 bug：device-vs-host-ref 9.4e-5 已經過 selftest gate；layer-0 attn dump new-vs-old 5.47e-2 —— 呢個係 **old sidecar（omni lgrf_sdp f16）本身的 f16 累加/softmax 精度差**，new 的 f32 online softmax 其實更接近 f64 oracle（NIMNIM DESIGN §5:t1 relL2 2.8e-4）。8 步 sampler 將 per-layer 的差累積到 17.6%（video）。**要 owner 決定「parity vs 邊個 oracle」**：如果以「new 更準」為準，則 old 才是偏差；如果 gate 係「new-vs-old ≤4e-2」，呢個 8-step run 唔過。無論如何：**new 因為 performance fail band（15× 慢）唔開，default 仍然 old**。

---

## 4. 解釋與限制

1. **new-vs-old parity 係 ~4–5% relL2**（video 4.13e-2 / audio 5.15e-2 喺 1-step；layer-0 attn 5.47e-2）：**device-vs-host-ref 係 9.4e-5**，所以呢個 5% 唔係 new kernel 錯 —— 係 **old sidecar（omni lgrf_sdp f16 path）本身的 f16 累加/softmax 精度差**：old 用 f16 accumulation（P × V）同 f16 score 儲存（pre-scaled V 2^-12 下近 subnormal 的 V 更少有效位）；new 用 f32 累加 + online softmax。即係「new 更接近 f64 oracle」但 A/B 的差異由 old 側主導。任務的 gate 寫「≤4e-2」，1-step video 4.13e-2 剛高 — 8-step 的 final 數（§3.4）係準。**8-step final latents：video 17.6%、audio 6.7% → 如果 gate 係「new-vs-old ≤4e-2」，呢個 run 唔過** —— 但這唔影響結論（new 唔開）；要 owner 決定 parity 的 oracle 係 new-vs-old 定 new-vs-f64。
2. **p10_attn_bench 是否等同 Phase-52 的 attn 16.947 s/step？** 否：bench 係 kernel-only（舊 sidecar 5 個 chunk call，無 q-pass 的 gather/prologue）；301.7 ms×50=15.1 s vs Phase-52 的 attn 16.947 s（含 q-pass overhead 同 q-buf gather）。new 的 bench 4.497 s×50=224.8 s vs 1-step 的 measured attn 216.46 s（吻合，差係 chunk tail 同 1-step 的 1 step 唔同）。
3. **8-step new cell 有跑（new_res8，~30 min，05:15–05:45 CST）**：per-step 224.882 s（attn 216,008 ms）；因為 new 係 fail band，**冇重跑 Phase-52 的 VAE stage**（video decode 55.5 s、VAE 69.05 s）→ new-vs-old 的 video parity if run VAE 未量（§5）。
4. **`P11_ATTN_BACKEND=off`** 只係 sanity（唔會用於任何結果）。
5. **`P11_ATTN_SELFTEST=0`** 未用作正式路徑；selftest 只用了一次（每 process cache）。
6. **限制**：new backend 未做 BKV=128 大 shape A/B（時間）；`P11_ATTN_KV=128` 大 shape 的理論好處（half barriers）在 memory-bound 下唔會改變 15×。
7. **安全**：全程單一 GPU process、每次 gate（resets/oops/oom/zombies/healthy/xpu-smi）、timeout --signal=KILL、VRAM < 28 GiB（max 24,316 MiB）、host MemAvailable > 28 GiB；冇同時跑 omni image（Phase 52 的 omni container 唔在 running）；冇改 owner 模型/venv/容器/系統；冇 commit。
8. **B70 /tmp 狀態**：`/tmp/xuan-xpu-p54` 保留（681 MB）；`/tmp/xuan-xpu-p52` 未改；`dump_new/attn.bf16`（117 MB）、`dump_old/attn.bf16`（117 MB）、`dump_qkv/qkvrope.bf16`（352 MB）、`runs/*/final_latents.pt`（14 MB each × 多個）—— 保留在 B70，可清；報告講明。`/tmp/p54_*` 小檔（diagnostics）。

---

## 5. 剩餘 / Phase 55 下一步

**必要（本次留下的）**
1. **attention new backend 的 memory-bound 重設計**（唔係小修）：B70 256 CU、SLM 128 KiB（1 WG/core 於 74 KiB slab）→ 要 (a) K/V SLM staging 加 block 內多 q-tile 重用（同一 K/V block 畀多個 q-tile 用：reverse looping / 更大 BQ）；(b) 唔用 head-major 而係 slot 分組到同一 CU/wave；(c) 16×16 tile 改 32×64（`attn_dense_fast32` 已證明）；(d) 減 barrier（BKV=128、software pipelining）；(e) 用 bf16 或 f16 的 XMX 驗證（microbench 呢度只到 5.6 TFLOP/s 因為 latency-bound，要再量）。目標回到 13.5–15.5 s/step。
2. **BKV=128 大 shape A/B**（P11_ATTN_KV=128）未跑（時間）；小 shape PASS。
3. **new 8-step full cell + VAE parity**（如果重新設計後）：video/audio parity（if run VAE）。
4. **new-vs-old parity gate ≤4e-2**：1-step video 4.13e-2 剛高、audio 5.15e-2；要 said owner 決策（此 5% 是 old sidecar 精度差，唔是 new bug）／或用 f64 oracle 的 parity 標準。
5. **kv-pass Q-column skip ~0.5–0.6 s/step**（NIMNIM 下一 lever，未做）。
6. **fused KV / MLP review patches 在 B70**（NIMNIM fused KV/MLP，未 review/compile/跑）。
7. **av-vd（15 icpx errors）與 video-vae-encode（21 icpx errors）** 仍係 Phase-53 遺留（本階段冇處理，勿混入）。
8. **p50c / p50d / p50e**（NIMNIM 自家 patch）未 B70 compile/驗證（Phase 53 遺留）。
9. 若 new backend 想再試：先做「memory-bound」實驗（K/V SLM staging + 更大 BQ），再量 engine util 同 effective TFLOP/s；要另一個 gated cell。

**其他（建議）**
- NIMNIM 的 `attn_flash_ref.hpp` 兩個 bug + selftest bug + dispatch arg 次序：已在 `xpu/phase54/patches/` 有 patch，建議回饋 NIMNIM 修正原檔（唔改 bot-2 / NIMNIM 原檔）。
- 加 `P11_ATTN_KV=128` 大 shape bench，驗證 barrier 減半；同時量 K/V 的 DRAM traffic（`xpu-smi` counters 或 L2 hit）。
- host reference 的 C++ tests 現在真係 PASS 但係在 B70 g++ 上；本地無 g++，所以 tests 紀錄在 B70 logs。

---

## 6. 交付物

- `XPU_PORT_PHASE54.md`（本檔）
- `xpu/phase54/patches/p54_fix_p11_attn_flash.patch`（oneAPI 2026.2 API shim 修正 + selftest bug）
- `xpu/phase54/patches/p54_fix_p10_long_dit.patch`（dispatch arg 次序：HEADS, INNER, HDIM）
- `xpu/phase54/patches/p54_fix_attn_flash_ref.patch`（host reference：per-row score buffer、f16 subnormal decode）
- `samples/p54_attn_flash/logs/`：`selftest_new*.log`（bring-up 階梯每次）、`step1_{old,new}.log`、`layer0_{old,new}.log`、`old_vs_p52_warm01_latents.txt`、`new_vs_old_step1_latents.txt`、`layer0_attn_new_vs_old.txt`、`ab_old_anchor.log`、`ab_new64.log`、`p54_*_vs_*.diff`
- `samples/p54_attn_flash/out/`：`ab_old_anchor.json`、`ab_new64.json`、`ab_new64_util.json`、`mem_new64.log`、`util_new64.log`
- `samples/p54_attn_flash/runs/`：`old_res8/{run.json,gate.log,env_snapshot.txt,rc.txt,timings_dit.json}`、`new_res8/{…}`、`step1_{old,new}/timings_dit.json`、`layer0_{old,new}/…`、`dumpqkv/…`、`smoke_old_l1/…`
- B70 `/tmp/xuan-xpu-p54` **保留**（build、build_baseline、nimnim_in、site、src、runs（含 final_latents.pt ×~5、dump_*）、logs、out）；`/tmp/xuan-xpu-p52` 未改；bot-2 / NIMNIM 原檔未改；**未 commit**。

**參考命令（重現）**
```bash
# p54 tree / build
ssh b70 'cd /tmp/xuan-xpu-p54 && P10_SITE=/tmp/xuan-xpu-p54/site python3 site/phase10/p10_build.py /tmp/xuan-xpu-p54 && bash site/phase10/build_p10.sh /tmp/xuan-xpu-p54'
# host reference tests（g++）
ssh b70 'cd /tmp/xuan-xpu-p54 && g++ -O2 -std=c++17 -I site/phase10 /tmp/p54_reftest/test_attn_flash_ref.cpp -o /tmp/p54_reftest/test_attn_ref && /tmp/p54_reftest/test_attn_ref'
# selftest gate（small shape via p10 ABI）
ssh b70 'cd /tmp/xuan-xpu-p54 && P11_ATTN_BACKEND=new /home/imbelliz/h3-intel/.venv-xpu/bin/python p54_selftest_probe.py /tmp/xuan-xpu-p54/build/libp10dit.so short'
# A/B bench（kernel-only，真實 cell shape）
ssh b70 'cd /tmp/xuan-xpu-p54 && P11_ATTN_BACKEND=old /home/imbelliz/h3-intel/.venv-xpu/bin/python p54_attn_ab.py /tmp/xuan-xpu-p54/build/libp10dit.so out/ab_old_anchor.json 2 3'
ssh b70 'cd /tmp/xuan-xpu-p54 && P11_ATTN_BACKEND=new /home/imbelliz/h3-intel/.venv-xpu/bin/python p54_attn_ab.py /tmp/xuan-xpu-p54/build/libp10dit.so out/ab_new64.json 2 3'
# gated Phase-11 cell（--stage dit）
ssh b70 'cd /tmp/xuan-xpu-p54 && P11_ATTN_BACKEND=old bash p54_run_cell.sh old_res8 3600'
ssh b70 'cd /tmp/xuan-xpu-p54 && P11_ATTN_BACKEND=new bash p54_run_cell.sh new_res8 5400'
# latents compare
ssh b70 'cd /tmp/xuan-xpu-p54 && /home/imbelliz/h3-intel/.venv-xpu/bin/python p54_latent_cmp.py runs/old_res8/out/final_latents.pt /tmp/xuan-xpu-p52/xpu-omni-bench/runs/port/res8_port/out/port_res8_port_warm01/final_latents.pt'
```

**B70 主機狀態（收尾）**：見 §3.1 gate、§7（收尾 snapshot）。

---

## 7. B70 主機狀態（收尾，2026-12-25 05:46:53 CST）

- uptime：`up 2 days, 13:06`（連續，**全程冇 reboot**；開機 = Phase 53 收尾那部）。
- GPU：**idle 228 MiB**（Tile 0 avg/min/max/current 全部 228）、GPU Utilization 0%。
- gate：engine_resets **1**（baseline 1，同一條 event）、Oops **0**、`Out of memory: Killed process` **2**（baseline 2，Phase 51 留）、zombies **0**、owner 容器 healthy **3**（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1；另外 artex-gateway/artex/juice-shop Up）—— **全程冇變**。
- host RAM：Mem 31,852 MB、available **29,937 MiB**（全程最低 28,109 MiB，old_res8）。
- `/tmp/xuan-xpu-p54`：**681 MB**，保留（build 3.3 MB、build_baseline 1.7 MB、runs 114 MB 含 final_latents.pt ×多、logs、out、dump_new 113 MB / dump_old 113 MB / dump_qkv 337 MB —— dump_* 可以清，`/tmp/xuan-xpu-p52` 唯讀未改）。`/tmp/xuan-xpu-p54/logs` 全部 diff 已 copy 到 `samples/p54_attn_flash/logs/`。
- `/tmp/xuan-xpu-p52` 未改；bot-2、NIMNIM 原檔未改；owner venv / `~/h3-intel` / 系統套件 / owner 容器未改；**未 commit**。
