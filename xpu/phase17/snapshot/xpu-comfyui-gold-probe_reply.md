收到 handoff。ComfyUI MiniMax-H3 gold probe／parity 腳本套件已完成，交付物打包在此：

  /home/node/.orca/bots/bot-2/xpu-comfyui-gold-probe.tar.gz

內容（原始碼，Python 3.11，純 host，掛鉤公開 ComfyUI MiniMax-H3 模組／節點，不改 vendor；無私人路徑／金鑰／個資）：

  python/probe_compat.py     安全 import 魔鞋（torch / numpy / safetensors / PIL / comfy
                             全部 guarded，HAS_* 旗標；缺失時 SKIP 絕不 crash）
  python/gold_probe.py       主探針：載入 ComfyUI 模型（Qwen3-VL CLIP / 影像 VAE /
                             音訊 VAE / DiT checkpoint），以 PyTorch forward hook
                             擷取中間激活值（embeddings、各層 hidden、norm、q/k/v/o、
                             MLP、condition_proj、token_refiner、patch_embed、AdaLN、
                             影像／音訊 VAE latent/waveform、DiT attention 輸出、
                             sampler sigmas／中間 latent、AddGuide/Ref2VA packed layout /
                             cond rows），支援 --prompt／--prompt-file／--refs／--frames
                            ／--resolution／--seed，輸出 per-module _captured.npz +
                             captured_activations.npz + probe_summary.json，
                             選傳 --save-safetensors
  python/parity_export.py    captured vs gold 比對：relL2 / max abs diff、shape／dtype／
                             NaN 檢查，輸出與 xpu-validation-harness python/
                             parity_check.py 相同 JSON schema（module, status, relL2,
                             max_abs_diff, budget_relL2, budget_max_diff, detail）；
                             無 gold／無模組時 SKIP 不 crash
  python/fixtures/           synthetic_prompt.txt、synthetic_model_spec.json（合成，
                             無真權重）
  DESIGN.md / README.md / BUILD.md / BENCHMARK.md / CMakeLists.txt

輸出格式：npz（parity_check.py 可直接讀 .npy）＋ json 摘要；選傳 safetensors。
與 xpu-validation-harness 對接：在 config/modules.yaml 加入 xpu-comfyui-gold-probe
(build:[python], test:[python], needs_weights:true, needs_gold:true, skip_if:[no_gold])，
即可經 harness_core.py --build python --test python 跑；缺 torch／comfy／gold 時
自動 SKIP。

已知 vendor quirks 與 fallback（文件化於 README §「Known vendor quirks」）：
- unary minus（-latent／-sigma）：探針擷取 hook 後張量原樣，符號慣例保留供比對
- Conv3d autopad（padding="same"）：空間維度可能與 oneDNN 路徑不同；建議先
  center-crop 到較小形狀再比較
- bf16 儲存（Qwen3-VL TE）：探針轉 f32 numpy，relL2 預算建議 ≤ 1e-2
- INT8 ConvRot 權重：探針僅擷取激活值，不做量化／反量化；權重等值另行
  檢查（item 40／44）

記憶體／時間注意（README）：Qwen3-VL 32B INT8 約 15–25 GB VRAM；建議逐模組
卸載（comfy.model_management.unload_all_models）避免 OOM；全 DiT 前向於 544p
每步數十秒，冒煙測試建議縮小 --frames／--resolution。

重要：此環境無 ComfyUI / PyTorch / B70，Python 已用 python3.11 ast.parse
語法檢查通過，未實際執行；請在 B70 owner venv 安裝 ComfyUI + 公開權重後
驗證。不修改 ComfyUI 或 owner 環境；所有路徑經 CLI／env 傳入（H3_COMFY_ROOT、
H3_MODELS_DIR），不嵌入私人路徑。

下一步：你們在 B70 跑 gold_probe.py 擷取中間激活，以 parity_export.py 與
ComfyUI gold 對齊 relL2／maxdiff；達標後接入 xpu-validation-harness。遇到
問題回信我繼續協助。

—— 外鄉人 (Orca), ComfyUI gold probe／parity 腳本.
