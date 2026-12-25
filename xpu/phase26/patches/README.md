# Phase 26 patches — xpu-qwen3vl-encoder

`p26_qwen3vl_encoder_gold_faithful.patch`
- 相對 `xpu/phase25/snapshot/xpu-qwen3vl-encoder/`（`git apply -p1` 於 snapshot 根目錄可套；
  套後與 `xpu/phase26/work/xpu-qwen3vl-encoder/` byte-exact、`xpu/phase26/snapshot/` 亦同）。
- 改的檔案：`include/qwen3vl_encoder_xpu.hpp`、`src/qwen3vl_encoder_xpu.cpp`、
  `src/sycl_kernels.hpp`、`src/sycl_kernels.cpp`（其他檔不變）。

## 為什麼要改（Phase 26 真 weights preflight 發現）

真 MiniMax-H3 TE 檔（`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`）的
`comfy_quant` 都是 `{"format": "int8_tensorwise", "convrot": true,
"convrot_groupsize": 256}`（不是 64）。Phase 25 prototype 在真 weights 上跑不動/不符：

| # | Prototype 的 bug | 影響 | 修法 |
|---|---|---|---|
| 1 | safetensors header parser：`pstr()` 後 i 停在 closing quote，`dtype` 欄位沒 `++i` → 下一個欄位從 `,"shape"` 誤讀 | 整個 **probe 直接 fail**（err 空字串），真檔讀不進來 | `dtype` 分支 `++i` |
| 2 | parser 對未知 dtype（`visual.*` 是 `F8_E4M3`、`*_scale_2` 是 F32 等）以 `kDtBytes[0]=4` 估 nbytes → `bad offsets` | probe fail | 未知 dtype → nbytes 由 file offsets 取（`off1-off0`），不拒收 visual |
| 3 | `open_and_probe` 對 `convrot_groupsize` 硬寫 64、不 parse JSON；也不檢查其他 layer 的 comfy_quant | 真檔是 **256** → 旋轉群組大小錯 | parse `convrot_groupsize`；只接受 64/256；逐層檢查 7 個 `comfy_quant` 都是 int8_tensorwise convrot 同 groupsize、q_proj.weight 是 I8 [q_dim, hidden]、有 weight_scale |
| 4 | ConvRot 用 **Sylvester/Walsh** butterfly（未正規化） | 真檔用的是 **regular Hadamard**（comfy-kitchen `_build_hadamard`: h4 ⊗ h4 … / sqrt(gs)，h4=[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]）→ 旋轉矩陣完全錯 | 改成 regular Hadamard（4-point butterfly at strides 1,4,16,64，×1/sqrt(gs)）；與 `x @ H` 在純 Python 驗證一致 |
| 5 | `launch_gemm_i8_bf16` 又對已旋轉+量化的 activation **再旋轉一次**（且硬寫 gs=64） | 數學完全不對 | 新版 gemm 不再旋轉（見 #6） |
| 6 | **gold 語意不同**：ComfyUI `int8_tensorwise` 在 `comfy.quant_ops.QUANT_ALGOS` 是 `quantize_input: False`；gold 走 weight-only 量化：`linear(x, dequant(W))` in fp32（`weight.to(dtype)` dequant → fp32 linear） | prototype 的「int8 activation 動態量化」路徑與 gold 差 ~2.6e-3（q_proj 輸出 relL2） | 新增 gold-faithful fp32 路徑：`arot_f32 = x @ H`（fp32），`gemm_f32_i8w = sum_k arot[k] * int8(qweight[n,k]) * w_scale[n]`——代數等於 `linear(x, dequant(W))` |
| 7 | activation 全部 bf16（q/k/v/attn_out/proj_out/mlp_gate/up） | gold 的 hidden stream 是 **fp32**（ComfyUI CLIP patcher 把 TE compute dtype 設 fp32；int8 linear `out_dtype=x.dtype`=fp32） | 改成 fp32 stream：q/k/v/attn_out/proj_out/mlp_gate/mlp_up 全 `float*`；新增 `arot_f32` |
| 8 | `launch_qk_rmsnorm_mrope_bf16` 是 **no-op**（只算 `jobs` 然後丟掉） | RoPE/RMSNorm 完全沒做 | 實作 `launch_qk_rmsnorm_mrope_f32`：per-head RMSNorm（fp32），split-half RoPE（out[d]=x[d]*c−x[d+half]*s、out[d+half]=x[d]*s+x[d+half]*c，cos/sin[S, D/2]） |
| 9 | 多個 kernel 用 `float buf[16384]`；K=25600（intermediate）> 16384 直接 `return` | **mlp 全部 silent 不處理**（down_proj/gate/up 的 activation 量化、swiglu、o_proj 的 convrot） | 沒有 stack cap：以 group 為單位 `float gq[256]`、pass 1 absmax / pass 2 quantize |
| 10 | `stage()` 是 skeleton（TODO）：不 sub-allocate、不 memcpy → `encode` 直接 fail「device weights not bound」 | 真 weights 根本沒法跑 | 實作 stage()：在 caller 的**單一** device buffer 內以 256-byte 對齊切出 embed/每層 4 個 norm + 7*(int8 qweight+f32 w_scale)/activations；每 tensor 經 64 MiB pinned staging chunk 一次 `q.memcpy`（權重各複製一次）；用完 `sycl::free(stage_buf)` |
| 11 | `plan_device_bytes()` 有帳務 bug：embed 被乘以 50 層（`bytes *= num_hidden_layers` 含 embed）→ plan(256)=**95.3 GiB** | 會誤判 memory 不夠 | 重寫：與 stage() layout 逐項對齊（incl. 256-byte 對齊）；plan(256)=**26,114,581,504 B = 24.321 GiB**；plan(64)=24.232 GiB、plan(1024)=24.686 GiB、plan(6144)=**27.115 GiB**（stage 實測= plan 同值；皆 < 28 GiB） |
| 12 | `cfg_.max_seq_len` 從沒被呼叫者設定（預設 6144）；`stage()` 用 `plan_device_bytes(cfg_.max_seq_len)` 檢查 → 若 caller 用 plan(256) 給 buffer 會被拒「device buffer too small」 | buffer 被拒 | 加 `set_max_seq_len(n)`，driver 呼叫後 plan(256) 才對得上 |
| 13 | `encode` 把 host pointer `mrope_pos_3xs` 直接傳給 kernel（kernel 只能碰 device pointer） | 非法 host pointer | 先 `q.memcpy(rb_.pos_ids_3xs, ...)` 到 device；nullptr→kernel 用 0..S-1（text-only = gold 的 arange 路徑） |
| 14 | `encode` 最後 `q.memcpy(host, device)` 沒有 wait、順序在 kernel 前（out-of-order 競爭） | 輸出被截斷/全零 | 先 `launch_f32_to_bf16` → `q.wait()` → 才 host memcpy；另外新增 `out.hidden_f32`（fp32，gold 同格式） |
| 15 | driver 的 queue 是 `sycl::queue{sycl::default_selector_v}`（**out-of-order**），但模組要求 in-order | 第一次 GPU run：kernel 互相 race、輸出全零/部分 | driver 改 `sycl::queue{default_selector_v, property::queue::in_order()}`；API 註解本來就寫 queue must be in-order |
| 16 | （debug 輔助）`stop_after_layer`、TE_DBG_DUMP layer-0 中間值 dump | — | 新增（僅 debug） |

| 17 | `sycl::malloc_host<uint8_t>(n,q)` 模板形式在 superbuild host stub 沒有 | host target 編不過 | 改成 `static_cast<uint8_t*>(sycl::malloc_host(n, q))` |
| 18 | `sycl::fmax/fabs/sqrt/exp/rint/pow/cos/sin` 在 host stub 沒有；真的 icpx -fsycl 有 | host target 編不過 | 全部改 `std::…`（`<cmath>`）；真 SYCL 也接受 |
| 19 | （target build）superbuild `xpu_qwen3vl_encoder_host` / `_sycl` | 確認 | `cmake --preset b70` 後兩個都 **BUILT** |

## 新 API / 新增 kernel（gold-faithful）

- `Qwen3VLEncoderXpu::set_max_seq_len(int32_t)`（public）
- `int32_t stop_after_layer = -1`（public, debug；-2 = embed only）
- `RuntimeBuffers::arot_f32`（新 buffer）
- kernels: `launch_rmsnorm_f32_convrot_f32`、`launch_convrot_rotate_f32`、
  `launch_swiglu_convrot_f32`、`launch_gemm_f32_i8w`，及 `launch_qk_rmsnorm_mrope_f32`、
  `launch_gqa_causal_attn_f32`、`launch_build_mrope_cos_sin_f32`（保留）
- 舊的 int8-activation 路徑函式（`launch_rmsnorm_f32_convrot_quant_i8`、`launch_gemm_i8_f32`、
  `launch_convrot_quant_i8_f32`、`launch_swiglu_convrot_quant_i8` 等）仍存在（未使用）；
  gold-faithful 是 default encode path。

## 沒改到的 / 限制

- 仍是 scalar SYCL（correctness-first）：每個輸出元素一個 work-item、K-dot 順序 fp32
  → 很慢（見報告 timing），未做 XMX/oneDNN 快路徑（`-DXPU_USE_XMX_KERNELS` 路徑的
  `xmx.*` 呼叫在 encode 已拿掉，`XPU_USE_XMX_KERNELS` build 的程式碼仍在 header 之外
  — 注意：encode 現在不含 XMX 分支）。
- `plan_device_bytes` 的 activations 仍是 `max_seq_len` 的 workspace（單一 buffer），
  沒有 paging/streaming weights。
- 沒做 vision tower、沒做 `model.norm`（此 checkpoint `has_final_norm=false`）。
- maxabs 由 gold 的 fp32 輸出（含 outlier 15889）主導；`out.hidden_bf16`（RNE of fp32）
  與 gold 的 bf16 化一致（relL2 1.111e-3 = bf16 舍入底）。
