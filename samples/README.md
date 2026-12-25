# samples/

這個目錄保留各 Phase 的 golden reference、parity 摘要、日誌、小型輸出與實驗腳本，方便對照 `XPU_PORT_PHASE*.md` 與 `xpu/phase*/patches/`。

## 大型檔案未納入 git

為避免超過 GitHub 的單檔 100MB 限制與 repo 大小限制，以下大型生成陣列沒有提交到 git（仍保留在原始工作區 / B70 的對應樣本位置）：

- `samples/**/*.npy`（例如 `frames_uint8.npy`、`video_0_qwen.npy`）
- `samples/**/*.bf16`（例如 `gold_diag/*.bf16`、`te_refs/cond.bf16`）

此外 `.gitignore` 也已忽略模型權重（`.safetensors`、`.pt`、`.bin`）與影音/圖片輸出（`.mp4`、`.wav`、`.png`、`.jpg` 等）；這些檔案不在本 repo 中。

## 已保留的內容

- 各 Phase 的 README、JSON 摘要、parity 數據、log 與小型測試檔
- curated 的小型 `.npz` / `.f32` 對照資料
- incident 紀錄：`samples/p62_minharness/incident/`（Phase 60/61 的 probe Oops 事件）
- 各 Phase 的 harness/verify 腳本與環境快照

## 參考

- 原始引擎：<https://github.com/yixuzang01-design/xuan>
- 效能比較目標：<https://github.com/intel/llm-scaler/tree/main/omni>
- 完整階段報告：`../XPU_PORT_PHASE*.md`
