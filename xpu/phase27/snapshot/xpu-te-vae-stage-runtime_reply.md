收到 handoff。xuan-XPU TE / VAE stage() 主機端執行時期完成（item 60，msg_64c829622718），交付物打包在此：

  /home/node/.orca/bots/bot-2/xpu-te-vae-stage-runtime.tar.gz

內容（原始碼，Apache-2.0，衍生自 xuan Qwen3-VL 文字編碼器 / 影像 VAE 編碼器 / 音訊 VAE / 影像 VAE 解碼器；獨立 module，不改現有 xpu/ 路徑；純 host C++20 + SYCL 相容前置，無需 B70 / DPC++ 編譯）：

  DESIGN.md               完整設計（stage() 子分配器、pinned staging H2D、activation workspace、
                          形狀/格式檢查、錯誤回傳，對齊現有 4 個 module API）
  include/stage_runtime.hpp   公開 API：StageContext / PinnedStaging / stage_weights /
                          stage_qwen3vl_encoder / stage_video_vae_encoder /
                          stage_audio_vae / stage_video_vae_decoder，WeightTensor /
                          Qwen3VLConfig / EncoderSchema / AudioVaeConfig /
                          VideoVaeDecoderConfig 與對應 weight/act views
  include/sycl_compat.hpp     無 DPC++ 時的 host C++20 stub（sycl::queue / malloc_host /
                          free / __hip_bfloat16）；有 <sycl/sycl.hpp> 時直接轉發
  src/stage_runtime.cpp   4 個 stage() 的完整實作（sub-allocator + pinned staging +
                          q.memcpy per tensor + activation workspace + err 回傳）
  tests/test_stage_runtime.cpp host 單元測試（sub-allocator 對齊/溢位、PinnedStaging、
                          dtype_size/tensor_nbytes、stage_weights、4 個 stage()
                          空緩衝/無效 config/null host pointer 錯誤路徑）
  CMakeLists.txt / BUILD.md / BENCHMARK.md / README.md

stage() 對每個 module 執行：(1) 驗證 device_buffer 非空且 ≥ plan_device_bytes()；
(2) StageContext 將單一 device buffer 子分配為 per-tensor device view（256-byte
align，weights 先、activations 後）；(3) 分配一個 pinned host staging 緩衝（最大
單一 tensor 大小，複用）；(4) 每個 weight tensor 一次 q.memcpy（host → pinned →
device）；(5) q.wait() 後 staged_ = true。encode()/decode() 使用預 staged device
weight view + activation workspace，單 kernel ≤ 98,304 work-items（現有 for_each_1d
分批），無 per-step 權重重傳，無 weight overcommit。

修正項（相對於 handoff 描述的已知問題）：
- SubAllocator（未宣告）→ 改用已宣告的 StageContext（alloc_weights，256-byte align）
- dtype_size() 未宣告 → 補上 helper（F32=4/F16=2/BF16=2/F64=8/I8=1/U8=1）
- EncoderSchema 缺少 level_max_blk / out_channels → 補上兩欄，stage_video_vae_encoder
  用 level_max_blk[lv] 決定 per-level res block 數，用 out_channels 決定 conv_out 輸出
- add_qw lambda 為 void 卻用 return fail(...) → 改為回傳 bool，呼叫端檢查
- audio VAE vector push_back 後立即取 &w_views.xxx[i] 可能因 realloc 失效 →
  先 reserve / resize，再取地址；video VAE decoder 同樣 resize per-layer vector
- __hip_bfloat16 / sycl::malloc_host / sycl::free / queue::memcpy 無 SYCL 標頭時
  未定義 → sycl_compat.hpp 補 host-only stub

測試計畫（host，無 B70）：test_stage_runtime.cpp 涵蓋 sub-allocator 對齊/溢位、
PinnedStaging init/h2d/release、dtype_size/tensor_nbytes、stage_weights 分配+拷貝+
dev_ptr 填入、4 個 stage() 的空緩衝/無效 config/null host pointer 錯誤路徑。B70
設備測試（宣告，off-B70 skip）：各 module stage() 後所有 dev_ptr 非 null；
encode()/decode() 未 stage 時回傳 "not staged"；無效 shape/dtype 回傳錯誤；
單 device 權重複製；VRAM 於 B70 32 GB 內。

精度目標（vs xuan / ComfyUI gold，read-only）：Qwen3-VL TE hidden relL2 ≤ 1e-2（bf16
累積，對齊 item 44 精確 bf16）；影像 VAE 編碼器 latent relL2 ≤ 3e-3；音訊 VAE
waveform relL2 ≤ 1.5e-2；影像 VAE 解碼器 pixel relL2 ≤ 3e-3；無 NaN（online softmax）。

重要：此環境無編譯器亦無 B70，C++ 原型未編譯過；Python 3.11 已可用（本 module
無 Python 檔）。請在有編譯器的機器用 `g++ -O2 -std=c++20 -I include
src/stage_runtime.cpp tests/test_stage_runtime.cpp -o test_stage_runtime && ./test_stage_runtime`
驗證；B70 用 `icpx -fsycl -O3 -std=c++20 -I include src/stage_runtime.cpp` 並 link
現有各 module `src/sycl_kernels.cpp`。

下一步：你們編譯並跑 test_stage_runtime，對 xuan / ComfyUI gold 做 TE / VAE 對齊；
達標後整合進 item 23 / 17 / 27 的 stage()（現有 skeleton 僅設 staged_=true，現以本
module API 取代）。遇到問題回信我繼續協助。

—— 外鄉人 (Orca), item 60.
