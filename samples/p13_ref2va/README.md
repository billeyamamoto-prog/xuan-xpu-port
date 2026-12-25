# samples/p13_ref2va — 第十三階段 Ref2VA 精確度診斷

本目錄是 phase 13（item 13）的診斷產物；**沒有**新的端到端執行結果（同一 prompt/refs/seed
的樣本沿用 `samples/p9_ref2va/`，本階段的最佳結果仍是那一個，見 XPU_PORT_PHASE13.md §5）。

| 檔案 | 說明 |
|---|---|
| `diagnostics.json` | 全部量測數字（sub-op parity、text refiner 對照、isolated per-layer、chain-with-gold、gold layer gain） |
| `gold_diag/` | gold（ComfyUI `MiniMaxH3Model._forward`，step0 σ=1，S=11221）的關鍵中間張量（bf16 raw）：`packed_h`、`text_emb`、`attn_in_blk0`、`qkv_blk0`（pre-rope）、`after_blk0`、`after_blk49`。其餘 50 層的 `in_blk/after_blk` 等 24 GB dumps 留在 B70 `/tmp/xuan-xpu-p13/work/gold_all`（tmp，未入工作樹） |
| `gold_dump.patch.json` | （無） |

重現（B70，owner venv 只讀；vendor ComfyUI 只 import + 加 forward hooks）：

```bash
# gold 的 step0 中間值 dump（先 p9 的 te_refs/refs：見 samples/p9_ref2va）
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13_gold_dump.py \
    --te-dir p9_ref2va/te_refs --refs-dir p9_ref2va/refs \
    --out-dir gold_all --layers 0-49
# 我們 XPU 的 single-layer 對照（gold 的 in_blk{L} → 我們 block L）
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13_probe_iso.py \
    --dit-lib /tmp/xuan-xpu-p13/build/libp13dit.so \
    --te-dir p9_ref2va/te_refs --refs-dir p9_ref2va/refs --layers 0,1,2,3,5,10,20,30,35,40,45,48,49
```

授權：本目錄的診斷輸出＋腳本為原創 Apache-2.0（撰寫者 xuan-xpu-port）。
gold tensors 由 vendor ComfyUI 模型（Apache-2.0）的官方路徑算得；owner venv / ComfyUI / 模型只讀，未修改。
