# Phase-56 incident: fused small harness segfault -> xe bcs engine reset (1 -> 2)

- 時間: 2026-12-25 06:59:24–25 CST (2026-12-24 22:59:24Z)，run: `work/xpu_p56_fused_small_test` (R=4, Sp=64, 真 dims 5376/7168/14336；synthetic data)。
- 症狀: 進程 2.4 s 後 **SIGSEGV** (`xpu_p56_fused_s[81762]: segfault at ffffeaab54dfd600 ip 0x409fdf`)，1 s 後 xe `Engine reset: engine_class=bcs`，`Faulted Address: 0x0000c001ffd40000` (FaultLevel 4)。stdout buffered → 無任何 harness 輸出。
- 根因 (靜態): addr2line 0x409fdf → `xpu_dit_perf_opt::ref_kv_projection`。harness 把 `dlw`（內含 **device USM** 指標 d_wqkv/d_sfc…）直接傳給 host reference `ref_kv_projection`（第 125 行），host 讀 `w.wqkv.weight[k]` → 讀 device USM 位址 → CPU segfault；host 死後 device 上 in-flight 工作 (ASID 670552) → xe bcs engine reset。
- 這與 baseline 的 1 個 reset (Dec 24 16:18:56, p47_standalone_ segfault at device-USM pointer 7151291ffff8 → 同樣 Faulted Address 0x0000c001ffd40000) 是同一 pattern：**host 先 segfault（device USM 指標當 host 用），殘留 in-flight 工作導致 bcs reset**。
- 判斷: 不是 fused device kernel 本身 fault。證據：(1) segfault IP 在 host `ref_kv_projection`；(2) fused KV wrapper 內部 `q.wait()` 後才 call ref → wrapper 已完整返回；(3) faulted 地址同 baseline host-segfault 事件。
- 但注意：`q.wait()` 只代表 enqueue 完成 / kernel 已 submit；fused KV 的 device kernel 是否正確產出未知（stdout lost）。
- 後果: resets 1→2 (需記錄、不再當 baseline 1)；oops 0；oom 2；zombies 0；healthy 3；uptime 連續、冇 reboot；GPU 之後 idle 228 MiB。
- 修正 (未跑): harness 應另建 host `DitLayerWeights h_dlw`（host vectors）給 `ref_kv_projection`，device `dlw` 只給 device wrapper。已備好 `samples/p56_dit_perf/xpu_p56_fused_small_test.cpp`（v1 原樣；修正版並未再跑）。
- 規則: 立即停手；之後未再做任何 GPU work（default-off cell 已完成於 incident 之前）。
