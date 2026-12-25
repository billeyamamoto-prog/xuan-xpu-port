# Phase 36 patches — xpu-qwen3vl-encoder

`p36_te_mmap_and_gemm_ilp.patch`
- 相對 `xpu/phase26/work/xpu-qwen3vl-encoder/`（Phase 26 gold-faithful 樹；`git apply -p1`
  於該樹根目錄可套；套後與 `xpu/phase36/work/xpu-qwen3vl-encoder/` byte-exact，已驗）。
- 改的檔案：`include/qwen3vl_encoder_xpu.hpp`、`src/qwen3vl_encoder_xpu.cpp`、
  `src/sycl_kernels.hpp`、`src/sycl_kernels.cpp`（其他檔不變）。
- 大小：682 行 diff（4 檔）。

## 內容（Phase 36 工作）

### A. Real mmap safetensors（`SafetensorsView`）
1. `open()` 不再 `std::ifstream ... buf_.resize(fsize); read(fsize)` 讀整檔 27 GB 到
   `std::vector`。改為 `::open(O_RDONLY)` + `pread` 讀 8-byte header length 與 JSON
   header（真檔 header 181,104 B）；JSON header 解析後，tensor payload 以唯讀
   `mmap(PROT_READ, MAP_PRIVATE|MAP_NORESERVE)` 直接 view（lazy page fault，不
   MAP_POPULATE）；`STensor` 新增 `uint64_t off`（相對 data_base 的 offset）。
2. **fallback**：`mmap` 失敗（或 `TE_NO_MMAP=1`）→ `mapped_=false`，payload 改由
   `read_at()` 以 `pread(fd_, ..., data_base_off_+off+done)` 逐段讀入（無整檔 copy）。
3. **bounds / 對齊**：每個 tensor 在 `parse_object` 驗
   `off0 <= off1 <= fsize - data_base_off` 與 `nbytes <= fsize - data_base_off - off0`
   （檔尾越界 → fail）；`copy_tensor()` 再用 `t.nbytes < nbytes` 二次守衛 +
   `read_at()` 再檢查 range。
4. `finalize_views()` 在整份 header 驗完後才把 mmap pointer 填進 `STensor`。
5. **read-only 原始檔**：`PROT_READ`、`MAP_PRIVATE`，不改模型檔；`close()` 會 `munmap` + `close(fd)`。
6. `stage()` 的 `copy_tensor()` 改用 `st.read_at(t.off+done, n, stage_buf)`（mmap memcpy
   或 pread），仍以 64 MiB pinned staging chunk `q.memcpy` 到 device（每 tensor 一次）。
   讀取失敗會回報 `stage: payload read failed`（不只誤報 buffer overflow）。
7. 新增 API（CPU-only 驗證用，encode 不用）：
   - `bool Qwen3VLEncoderXpu::read_tensor_bytes(const std::string& key, std::vector<uint8_t>& out) const`
   - `bool Qwen3VLEncoderXpu::mmap_used() const noexcept`
   讓 probe_mmap_test 可做 hash spot-check（FNV-64 vs Python 獨立 pread：全部 MATCH）。

### B. GEMM fast path（gold-faithful fp32 語意不變）
8. 新增 `launch_gemm_f32_i8w_ilp`：`gemm_f32_i8w` 的 unrolled-ILP 變體（1 個
   work-item/output，K 迴圈 4 個 partial accumulator + 尾段），fp32 reassociation
   ~1e-7（不是 bit-identical，但 relL2 vs gold 7.40e-6/4.74e-6/2.08e-6 @S7/16/30）。
9. 另有候選（預設關、可由 `TE_GEMM_MODE` 選）：
   - `launch_gemm_f32_i8w_vec`（4 欄/work-item，**bit-identical** 於 scalar，1.36 s/2.5×）
   - `launch_gemm_f32_i8w_ilp2`（2 欄/work-item，1.30 s）
   - `launch_gemm_f32_i8w_coal`（k-chunk + atomic，11.21 s，較慢；`__SYCL_DEVICE_ONLY__` 才用 atomic_ref）
10. `Qwen3VLConfig::use_gemm_ilp` / `use_gemm_vec`（預設 false）＋ `TE_GEMM_MODE=ilp|vec|ilp2|coal|scalar`
    （`encode()` 內環境 override）。預設 (`scalar`) 行為不變。
11. `encode()` 內 `TE_PROFILE=1` 的 per-op profiler（`q.wait()` 後累加 bucketed 時間，
    print 到 stderr）：gemm / rmsnorm / attn / rope_qk / swiglu / rotate / resid / embed / cos_sin。
12. `TE_NO_MMAP=1`：強制 pread fallback（測試 hook）。

## 沒有改的
- `plan_device_bytes()` and stage layout 不變（plan(256)=26,114,581,504 B=24.321 GiB；
  plan(1024)=24.686 GiB；plan(6144)=27.115 GiB）。
- 沒有接 `xpu-xmx-kernels` / oneDNN joint_matrix（見報告 §6：B70 的 int8 joint_matrix
  是 `uint8×uint8→sint32` 且 M≤8/N=16/K=32，且 probe 的 16×64 組合不支援 → device-side
  throw → bcs engine reset 26→27；XMX 接線列為尚未完成）。
- 沒有 commit；沒有動 owner venv / ~/h3-intel / 系統套件。
