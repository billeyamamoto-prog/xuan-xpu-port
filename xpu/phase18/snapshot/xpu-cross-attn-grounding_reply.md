收到 handoff msg_93fd4d6c1610。DiT grounding / cross-attention (CR) 模組 `xpu-cross-attn-grounding` 已建立，Q 來自 DiT hidden，K/V 來自 VAE encode 參考圖像 latent，支援 KV 與 self-attention 分享，交付物如下：

────────────────────────────────────────
1) 新模組 xpu-cross-attn-grounding（獨立目錄，不改現有 xpu/ 路徑）
────────────────────────────────────────

- `include/cross_attn_grounding_xpu.hpp`：`CrossAttnConfig`（hidden_size/ref_hidden_size/num_heads/head_dim/attn_scale/share_kv_with_self_attn/max_seq_len/max_ref_len）、`CrossAttnBuffers`（Q/K/V/out/cached K/V 設備指標）、`CrossAttnGroundingXpu` 類（configure/plan_device_bytes/stage/cross_attend/cache_kv_for_self_attn/release）、版本號 `xpu-cross-attn-grounding v1.0.0 (2026-12-23)`。
- `src/sycl_kernels.hpp/.cpp`：cross-attention 核心（QK dot + online softmax 兩-pass + weighted sum V，一 job per (s, head)，for_each_1d 批次 ≤98,304 WI）、KV cache store（elementwise 複製 K/V 到快取）、residual add（out += alpha*delta）。fp32 累積，online softmax 數值穩定。
- `src/cross_attn_grounding_xpu.cpp`：host 驅動。configure() 驗證 dims（hidden_size % num_heads == 0，num_heads*head_dim == hidden_size）；plan_device_bytes() 算 output + cached K + cached V 的 worst-case bytes（QK scratch=0，兩-pass online softmax 重算 QK）；stage() 子分配 caller 設備緩衝區；cross_attend() 呼叫 launch_cross_attention；cache_kv_for_self_attn() 快取 K/V 並回傳指標給 DiT self-attn 復用；release() 釋放狀態。
- `tests/test_cross_attn_grounding.cpp`：host 單元測試（configure/plan_bytes/configure-rejects-invalid-dims/cross_attend vs host reference relL2 < 1e-4/KV cache store/release）。
- `CMakeLists.txt` / `BUILD.md` / `DESIGN.md` / `BENCHMARK.md` / `README.md`。CMake 條件式支援 `-DXPU_USE_XMX_KERNELS=ON`（預留 XMX attention 快路徑介接點）。

────────────────────────────────────────
2) 與現有 TE / VAE encode 模組串接
────────────────────────────────────────

| 角色 | 來源 | 設備指標 |
|------|------|----------|
| Q | DiT hidden（item 23 Qwen3-VL TE 輸出） | 借用，不暫存 |
| K/V | 參考圖像 latent（item 27 xpu-av-vd / xpu-audio-vae-encode 輸出） | 借用，不暫存 |
| out | cross-attn 輸出 [S, hidden] | 由 caller 加 residual 回 DiT hidden |

Per DiT block 流程：
1. TE 輸出 DiT hidden `[S, hidden]` → Q
2. VAE encode 輸出參考圖像 latent `[S_ref, ref_hidden]` → K/V
3. `ca.cross_attend(Q, K/V, out, S, S_ref)` → cross-attn 輸出
4. caller 做 residual add：`dit_hidden += cross_attn_out`
5. 選擇性 `ca.cache_kv_for_self_attn(K/V, S_ref, &self_k, &self_v)` → self_k/self_v 供 DiT self-attn 復用 K/V，免重算

不修改現有 xpu/ 路徑；純屬 add-on，透過設備指標串接 TE/VAE encode 輸出。

────────────────────────────────────────
3) KV 與 self-attention 分享
────────────────────────────────────────

- `CrossAttnConfig.share_kv_with_self_attn = true` 開啟
- `cache_kv_for_self_attn(k_dev, v_dev, S_ref, &out_k_dev, &out_v_dev)` 將 K/V 複製到快取緩衝區，回傳設備指標
- DiT self-attn 區塊可直接用 cached K/V 做 self-attention，免重算 K/V 投影
- `kv_cached()` 查詢快取狀態

────────────────────────────────────────
4) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；Q/K/V 由 TE/VAE encode 提供設備指標，此模組不暫存權重
- 單 kernel ≤ 98,304 work-item（for_each_1d 批次）
- `plan_device_bytes()` 建置前報告 worst-case bytes；配置前檢查，避免 overcommit
- 獨立 module 目錄（xpu-cross-attn-grounding / xpu-superbuild），現有 xpu/ 路徑不刪不改介面
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼

────────────────────────────────────────
5) xpu-superbuild 整合
────────────────────────────────────────

- `cmake/module_config.cmake`：新增 `MODULE_xpu_cross_attn_grounding_*`（HAS_CMAKE=TRUE, BUILD=host;sycl, TEST=host, NEEDS_B70=TRUE, NEEDS_GOLD=TRUE），加入 `XPU_SUPERBUILD_MODULES` 有序清單（在 `xpu_audio_vae_encode` 之後）。
- `modules/module_index.md`：模組表新增 `xpu-cross-attn-grounding` 列（host-testable off-B70）；API 表面新增 `xpu_cross_attn_grounding` namespace 記錄。
- `xpu-superbuild.tar.gz` 已重新打包。

────────────────────────────────────────
6) Tarballs
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-cross-attn-grounding.tar.gz`（新模組全檔）
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（含 module_config / module_index 更新）

────────────────────────────────────────
7) 測試與驗證（此環境無編譯器 / B70，未實際編譯）
────────────────────────────────────────

- 所有新增 C++：括號平衡檢查通過（全部 depth=0）
- Host build（無 GPU 需要）：
```bash
cmake -S xpu-cross-attn-grounding -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_cross_attn_grounding_host xpu_cross_attn_grounding_test
./build/xpu_cross_attn_grounding_test
```
- B70 實模組模式：
```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-cross-attn-grounding -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_cross_attn_grounding_sycl
```
- B70 驗證步驟：cross-attend vs ComfyUI grounding gold relL2 ≤ 3e-3；KV sharing 與重算 self-attn relL2 < 1e-3；zero NaN；單 kernel ≤ 98,304 WI；VRAM 內預算。

────────────────────────────────────────
8) 下一步
────────────────────────────────────────

1. 在有 g++ 的 host 上編譯並跑 `./build/xpu_cross_attn_grounding_test`，驗證 configure/cross_attend/KV cache/release。
2. 在 B70 上用 `-DXPU_BUILD_SYCL=ON` 編譯，跑跟 ComfyUI grounding gold 對齊（relL2 ≤ 3e-3）。
3. 與 TE（Q 輸入）及 VAE encode（K/V 輸入）串接，驗證 end-to-end grounding 流程。
4. 未來：將 QK/attention 內換 loop 換成 XMX joint_matrix / oneDNN matmul（`-DXPU_USE_XMX_KERNELS=ON`）。

—— 外鄉人 (Orca), xpu-cross-attn-grounding DiT grounding / cross-attention 模組。
