# XPU 第八十二階段：Roadmap M1.3 — `P11_ATTN_MICRO` 預設改為 1（p82 tree）＋ gated 8-step 驗證（default；B3 micro3+alias chunk 8192）

日期：2026-12-26（CST 01:45–02:05；UTC 17:45–18:05）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p82`（由 `/tmp/xuan-xpu-p81` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p81` 未改（md5 不變）、`/tmp/xuan-xpu-p75/p74/p76/p79/p80` 保留 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。
環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 12:56→13:09（連續、冇 reboot）。**pre-run baseline（17:50:30Z）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / temp 42 °C / host avail 29,097 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**（快照：`samples/p82_default_micro/logs/p82_health_*.out`、各 run 的 `gate.log`。）

> **本階段一句話**：由 p81 `cp -a` 得 `/tmp/xuan-xpu-p82`，**唯一 source 改動**係 `p11_attn_micro.{hpp,cpp}` 加 `constexpr int kMicroDefault = 1;` 並令 `micro_flags()` 喺 `P11_ATTN_MICRO` unset 時回傳佢（bit 1 only，唔係 3；env 有設就照舊 `v > 0 ? v & 3 : 0`）；`micro_alias()`（default 1）／`micro_chunk_override()`／`p10_long_dit.cpp`／alias＋micro kernel 語意／validated dense path 全部不變。`icpx -fsycl` rebuild **rc=0／0 error／4 warning（同 p81 既有 4 個）**、lib md5 **7451dda597980f80c4d8cfe64706d4e7**（1,728,976 B）；lib-level ctypes check **ALL PASS**（unset→1、0→0、1→1、2→2、3→3、4/5/-1/abc/""→0；alias 1/0/1；chunk override 0/8192/0/0）；NIMNIM host mirror 原檔（唯讀執行）**alias 8/8、micro 4/4、flash 9/9 PASS**；tiny-S ABI smoke：no-env default ≡ `MICRO=0` ≡ `MICRO=1`（p82 lib 三個輸出逐位元組相同、ws 28.9 MiB alias 生效）。**Run 1（default，完全不設 `P11_ATTN_MICRO` env）**：gated 8-step full-cell GATE PASS、rc=0、wall 214.41 s、**forward avg 25,137.2 ms/step（−932.5 ms/step、−3.58% vs p75 old 26,069.7）**、attn 16,928.4／kv 3,423.6／mlp 3,409.0／upload 38.5（包 step0 89.1）／final 82.8／embed 177.0、ws 2,808.2 MiB、**VRAM peak 24,491 MiB（≤25.0 GiB ✓）**、host avail min 27,487、power 395 W、core 69 °C；**latents sha256 a211c114…（= p81 B2 = p75 old_res8，bit_identical、relL2 0.0、cos 1.0、max_abs 0.0、finite）**。**Run 2（B3，`P11_ATTN_MICRO=3` + `P11_ATTN_MICRO_CHUNK=8192`，alias default 1）**：GATE PASS、rc=0、wall 214.73 s、forward avg 25,177.2 ms/step（比 Run 1 慢 40.0 ms＝噪音）、ws 2,808.2 MiB、VRAM peak **24,491 MiB**、host avail min 27,391、power 403 W；latents 同 sha256 **a211c114…**（bit-identical）。**0 事故、0 retry、2 個 gated 8-step runs total**（上限 2）；**default 已正式切換為 micro=1**；收尾健康 resets 0→0、Oops 0、OOM 0、zombies 0、healthy 3、GPU idle 228 MiB、host avail 28,616 MiB。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 310，Roadmap M1.3）** | (1) p82 tree（p81 `cp -a`）把 `P11_ATTN_MICRO` default 0 → **1**（alias default 1 已生效；保留 env override 0/1/2/3、`P11_ATTN_MICRO_ALIAS=0`、`P11_ATTN_MICRO_CHUNK`、ws_free 防護）＋ rebuild/preflight；(2) **Run 1** gated 8-step default（不設 `P11_ATTN_MICRO` env）＋ **Run 2** 可選 B3 gated 8-step `P11_ATTN_MICRO=3`（alias 1、`P11_ATTN_MICRO_CHUNK=8192`）；最多 2 個 gated 8-step runs、異常即停不 retry；(3) `XPU_PORT_PHASE82.md`、`xpu/phase82/patches/`、`samples/p82_default_micro/`；不 commit、不改 validated dense path／其他模組、不開 `P10_USE_FUSED_KV/MLP`。 |
| **default 切換（唯一 source 改動）** | `p11_attn_micro.hpp`：加 `constexpr int kMicroDefault = 1;`（bit 1 only、**唔係 3**）＋註解更新；`p11_attn_micro.cpp` `micro_flags()`：env 未設 → `return kMicroDefault;`；env 有設 → `if (v > 0) return v & (kMicroGemmSkip \| kMicroChunk16384); return 0;`（**顯式 `P11_ATTN_MICRO=0` 回 0，舊路徑 bit-identical**）。`micro_alias()`（default 1）／`micro_chunk_override()`（unset → 0，只在 micro active 且 caller chunk=0 生效）／`p10_chunk_default`（override > bit2 > 8192）／alias 分支（`kvc = fc1; qc = fc1 + R*2*INNER; kvc_aliased=true`）／`p10_ws_free`（`if (!kvc_aliased)`）／kernel 語意 **全部不變**；`p10_long_dit.cpp` md5 **53f5b71f…** 不變。patch：`xpu/phase82/patches/p82_p11_attn_micro_default1_all.patch`（md5 a2e847bd…；2 檔 3 hunks 53 行）；md5 `p11_attn_micro.cpp 078a63e4… → a16ff95f999ac2be0e1fdd90cac661b8`、`p11_attn_micro.hpp c562e97e… → 47d1753b339022801293a640d1060190`。 |
| **build / preflight** | `p82_build.sh`（= p81 同 flags：`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl`）：**libp10dit rc=0、0 errors、4 warnings**（同 p81 既有：`'main' macro redefined` ×2、`self-comparison always evaluates to true` ×2 @ p10_long_dit.cpp:459）；**libp10dit.so md5 7451dda597980f80c4d8cfe64706d4e7**（1,728,976 B，p81 `7e504f86…` 保留為 `build/libp10dit_p81.so.bak`）；`libp6dit.so` rc=0／0 error／0 warn、md5 667d4b38…（同 p81）；`nm -D`：p10_open/reset/upload/forward/attn_bench/mem_info + `p11micro::{expand_kv, expand_q, micro_flags, micro_alias, micro_chunk_override}` 齊；ldd libdnnl.so.3（2026.1）。**lib-level ctypes 檢查**（`p82_micro_flags_check.py`，唔開 GPU handle）：`micro_flags()` unset→1、0→0、1→1、2→2、3→3、4→0、5→1、-1→0、abc→0、""→0；`micro_alias()` unset/0/1→1/0/1；`micro_chunk_override()` unset/8192/0/abc→0/8192/0/0；**default composite：flags=1、alias=1、chunk_override=0 → chunk 8192**（p81 lib 的 default composite 係 flags=0，即舊行為）。disasm 確認 unset 路徑回 1、env 路徑 `v>0 ? v&3 : 0`。**NIMNIM host mirror（原檔唯讀執行）**：`test_attn_micro_alias_py.py` **8/8 PASS**、`test_attn_micro_py.py` **4/4 PASS**、`test_attn_flash_py.py` **9/9 PASS**（exit 0；md5 e7ea0c0d…／fb5f5895…／e5eb5203… 不變）。 |
| **reset-only ws probe（`p82_ws_probe.py`，S=37740/M=2/chunk_rows=0，無 forward）** | `P11_ATTN_MICRO` unset → `p10_reset` 用**預設值**、ws [18470.8, **2808.2**, 21279.1]；`=1` → 同；`=3` + `P11_ATTN_MICRO_CHUNK=8192` → 2,808.2（override 壓過 bit2）；`=3`（chunk 預設）→ **4,180.3**（chunk 16384 + alias）；`=0` → 2,808.2。→ **unset = micro1（chunk 8192），唔係 micro3**；override/alias 語意保持。 |
| **tiny-S ABI smoke（單 process；`p74_smoke.py build/libp10dit.so … 128 0`）** | p82 lib：no-env default、`P11_ATTN_MICRO=0`、`=1` 三次（0.23–0.24 s forward、rc=0）輸出 **`.vo/.ao` md5 全部相同**（vo fa18e5d4…／ao e16c52af…；finite、absmax 1.6711/1.2535）→ default ≡ m1 ≡ m0（bit-identical）；ws 28.9 MiB（alias 生效，p74 無 alias 時 34.2）。**注意**：p82 smoke 的 payload 同 p81 B0 smoke 的 `out/p81_smoke/m0`（vo fcc3f929…）逐 byte 不同（唔係 parity gate：p81 的 smoke ABI 路徑跨 lib 唔逐 byte 可重現；兩次 p81 自己的 `out/smoke_m0` 同日 19:03 亦同 `p81_smoke` 唔同 → smoke 唔可以當 bit 級 gate，真 gate 係 8-step latents sha256）。 |
| **Run 1：gated 8-step **default**（`p82_default_res8`；`P11_ATTN_MICRO`／`_ALIAS`／`_CHUNK`／`P10_USE_FUSED_*` 全部 unset；chunk 參數 0）** | rc=0、wall **214.41 s**、**GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；`stopping after latents` 有）；log：`p10 reset S=37740 M=2 chunk=0: 0.02s mem weights/ws/total MiB [18470.8, 2808.2, 21279.1]`（chunk 8192 級 ws＝micro1）；**forward avg 25,137.2 ms/step**（[25147.3, 25073.7, 25127.9, 25146.1, 25157.6, 25157.3, 25152.4, 25135.5]；min 25,073.7／max 25,157.6）→ **−932.5 ms/step（−3.58%）vs p75 old_res8 26,069.7**、−28.3 ms vs p81 B2 25,165.5（噪音內、方向 m1 default 同 p81 B2 一致）；attn 16,928.4／kv 3,423.6／mlp 3,409.0／upload 38.5（avg；step0 89.1）／final 82.8／embed 177.0；sampler 203.9 s、DiT 213.5 s（load 8.8、refiner 0.73）；**VRAM peak 24,491 MiB**（top3 24,299/24,439/24,491；avg 23,006.7）→ **≤25.0 GiB ✓、<28 GiB ✓**；host avail min **27,487**（max 28,982）；power peak 395 W（avg 350.5）；core 69／mem 76 °C；util peak 100%（avg 95.9%）；**latents sha256 a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0**（= p81 B2 = p75 old_res8；`latents_cmp_vs_p75_old_res8.json` 與 `…_vs_p81_b2.json`：video/audio bit_identical=true、relL2 0.0、cos ≈1.0、max_abs 0.0、finite）。 |
| **Run 2：可選 B3 gated 8-step `P11_ATTN_MICRO=3` + `P11_ATTN_MICRO_CHUNK=8192`（`p82_m3_alias_chunk8192_res8`；alias unset → default 1；`P10_USE_FUSED_*` unset）** | rc=0、wall **214.73 s**、**GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）；log ws [18470.8, **2808.2**, 21279.1]（chunk 8192＝override 生效，bit1+bit2 active、alias 生效）；**forward avg 25,177.2 ms/step**（[25200.0, 25135.8, 25177.9, 25190.5, 25182.8, 25188.1, 25186.1, 25156.7]）；attn 16,960.0／kv 3,427.5／mlp 3,411.6／upload 38.7／final 82.7／embed 176.5；sampler 204.2 s、DiT 213.8 s；**VRAM peak 24,491 MiB**（top3 24,299/24,439/24,491；avg 23,251.9）；host avail min 27,391；power peak 403 W（avg 353.5）；core 69／mem 76 °C；**latents sha256 a211c114…**（= Run 1、p81 B2、p75 anchors，`cmp` 0 byte；`latents_cmp_vs_p82_default_res8.json`／`vs_p75_micro3_res8.json`：bit_identical、relL2 0.0、cos 1.0、max_abs 0.0、finite）。**比 Run 1 慢 40.0 ms/step（+0.16%，噪音）；VRAM 同 24,491（chunk 8192，唔係 chunk 16384）。** |
| **default 是否正式切換** | **是：`P11_ATTN_MICRO` unset → micro=1（bit1 + alias default1 + chunk 8192）已係 p82 lib 的正式 default**（Run 1 就係完全唔設 env 跑出嚟、log ws 2,808.2＝micro1、bit-identical、24,491 MiB、−3.58%）。`P11_ATTN_MICRO=0` 仍可還原舊路徑（bit-identical）；`=1/2/3`、`P11_ATTN_MICRO_ALIAS=0`、`P11_ATTN_MICRO_CHUNK=<rows>` override 全部保持。**micro3 作速度選項**：chunk 8192 + alias（Run 2）**bit-identical、VRAM 24,491＝同 micro1、速度同 micro1 無分別（噪音內）** → **唔值得單獨推廣為 default**；chunk 16384（`P11_ATTN_MICRO=3` 唔設 CHUNK、ws 4,180.3）**8-step 仍未有 B70 實測 VRAM/time**（p81 1-step 25,145 MiB；p75 micro3 無 alias 8-step 26,295 → alias −672 後預期 ~25.6 GiB 級、餘量薄；B3 本階段用 chunk 8192 保守走法）→ **留 Phase83 如要考慮 chunk 16384**（先 1-step 再 8-step ≤25.0 GiB 才算）。 |
| **gates / health** | 2 個 gated 8-step run 全部 **GATE PASS**（rc=0、latents stop line 有、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）。after：每次 GPU 回 idle 228 MiB（mon 最後 sample 415 係 after 快照前的短暫殘留；final 228）、leftover p11_run=0、xpu-smi ps nodata=1。收尾（18:01Z／02:03 CST up 13:07→13:09，冇 reboot）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / GPU idle 228 MiB / util 0 / power 60–61 W / core 47 °C / mem 56 °C / host avail 28,616–28,922 MiB / leftover 0。**0 事故**（冇 segfault/timeout/reset 0→1/Oops/OOM/SSH hang）、**0 retry**、**2 個 gated 8-step runs total**、單 process/queue/handle、timeout 900 s INT + 45 s grace（實際 wall 214.4／214.7 s）、單一 2 s xpu-smi sampler + 2 s host MemAvailable sampler + before/after gate snapshot。 |
| **事故／停止** | 0 事故。一次 **launch 未執行** 的小插曲：Run 2 第一次指令 `env P11_ATTN_MICRO=3 … -u P11_ATTN_MICRO_ALIAS …` 因 `env` 把 `-u` 放在賦值之後，`env: '-u': No such file or directory` 即時退出（**冇開 run dir、冇開 process、冇 GPU 動作**；已檢查 runs/ 無目錄、leftover=0、GPU idle、resets 0）→ 修正為 `env -u … P11_ATTN_MICRO=3 P11_ATTN_MICRO_CHUNK=8192` 再跑一次，即為 Run 2；**唔係 GPU retry**（第一個指令根本冇起到）。 |
| **結論 / 下一步（Phase83+）** | **M1.3 收斂：default = micro1（alias 1、chunk 8192）；`MICRO=0` 還原舊路徑 bit-identical；micro3 選項（chunk 8192 + alias bit-identical/VRAM-neutral；chunk 16384 待 8-step VRAM 驗證）。** Phase83 剩餘：**M1.4 VAE profiling/ndhwc/大 tile**（`55.37 s` 未解；`10.09 s` 未明開銷）；**M2 xuan-serve / Plato**；**M3 Spectral / Cache**；**M4 XeTLA**；（可選）chunk 16384 8-step micro3+alias VRAM 確認（預期 ~25.6 GiB 級、需 ≤25.0 GiB gate 才考慮 default）；fused KV/MLP on p10 未接（Phase79/80 結案：MLP fused 12.9× 慢；不收割）；R=8192 end-to-end、closed sidecar residual。 |

---

## 1. 背景 / 本階段目標（item 310）

- Phase 81（item 300；`XPU_PORT_PHASE81.md`）：p81 tree（p75 + NIMNIM alias patch）— B1 三個 1-step（micro0 anchor 26,083.4 ms／VRAM 23,795；micro1+alias 25,196.3／24,094；micro3+alias 25,121.4／25,145；三者 sha256 be08db94… bit-identical）；B2 8-step micro1+alias GATE PASS、bit-identical（a211c114…）、forward avg **25,165.5 ms/step（−904.2、−3.47%）**、VRAM peak **24,491 MiB（≤25.0 GiB）**；**default 未翻**（`P11_ATTN_MICRO` 仍 0）。建議正式 default 用 `P11_ATTN_MICRO=1`（alias default 1）；micro3+alias 待 B3 8-step 驗證 VRAM（預期 ~25.2–25.3 GiB）；p75 docs 舊數字 24,318/26,022 係 `current` 單點，Phase81 用 mon_summary `max` 重算 old_res8 24,507／micro3_res8 26,295。
- 本階段目標：(1) p82 tree（p81 `cp -a`）把 `P11_ATTN_MICRO` default 0 → **1**（alias default 1 已生效；保留 env override 與 ws_free 防護）＋ build/preflight（host mirror／lib-level check）；(2) 先檢查 B70 baseline，再做 **Run 1** gated 8-step default（不設 `P11_ATTN_MICRO` env，確認 default=1 生效、bit-identical、timing/VRAM 與 Phase81 B2 一致）＋ **Run 2** 可選 B3 gated 8-step `P11_ATTN_MICRO=3` with alias（本階段選 `P11_ATTN_MICRO_CHUNK=8192` 保守走法）；最多 2 個 gated 8-step runs、異常即停不 retry、不開 `P10_USE_FUSED_KV/MLP`、不改 validated dense path／其他模組；(3) 文件／交接；不 commit。
- 安全：baseline reset=0/Oops=0；單 process/queue/handle；timeout 8-step 900 s INT + 45 s drain grace；VRAM<28 GiB（monitor；B3 若接近 28 GiB 立即停手）；host RAM 31 GB headroom；模型/owner 唯讀；不改 owner/系統/容器；**任何 kernel launch ≤98,304 WI、SLM≤131,072 B**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner。

---

## 2. 設定

### 2.1 `/tmp/xuan-xpu-p82` 內容

- `cp -a /tmp/xuan-xpu-p81 /tmp/xuan-xpu-p82`（132 MB；p81 未改、md5 對過 `build/libp10dit.so 7e504f86…`、`src/p10_long_dit.cpp 53f5b71f…`、`src/p11_attn_micro.cpp 078a63e4…`、`src/p11_attn_micro.hpp c562e97e…`、`p81_run_cell.sh 2f9f7771…` 不變）。
- build 前備份 `build/libp10dit.so → libp10dit_p81.so.bak`（md5 7e504f86…，即 p81 lib）、`libp6dit.so → libp6dit_p81.so.bak`（667d4b38…）。
- 新 scripts：`p82_build.sh`（= p81_build.sh 改 R、log 名 p82_build_p10.log/p82_build_p6.log）、`p82_run_cell.sh`（= p81_run_cell.sh 改 R、`--name xuan_p82_$TAG`、leftover 訊息 p82；gating 邏輯不變）、`p82_mon_summ.py`（= p81_mon_summ.py、同 parse 含 `vram_top3_mib`）、`p82_micro_flags_check.py`（ctypes lib-level default／override 檢查）、`p82_ws_probe.py`（reset-only ws／chunk 檢查，S=37740/M=2/chunk 0）、`p82_pre/`（改前三個源檔 staging）。
- 既有 `runs/` 內 p81 的 4 個 run 目錄同 `runs_p75_anchor/`（old_res8/micro3_res8）照保留；新 run 用 `runs/p82_*`。
- `work/xpu/phase11/p11_run.py 5e63083b…`、`te_124f/` 照用（同 p75/p81；冇重跑 TE）。`p11_run.py` 唔讀 `P11_ATTN_MICRO`（grep 無 match）— default 只喺 lib 內（`p11_attn_micro.cpp` `micro_flags()`），故只改 lib 一處；runner 無 default 要改。

### 2.2 default 改動（p82 唯一 source diff）

- `xpu/phase82/patches/p82_p11_attn_micro_default1_all.patch`（md5 `a2e847bd23b9ec3dee55a576923651ec`；2 files changed, 3 hunks, 53 lines；`xpu/phase82/patches/p82_p11_attn_micro_default1_all.patch`）：
  - `p11_attn_micro.hpp`：`constexpr int kMicroDefault = 1;`（註解：bit 1 only、NOT bit 2 → default = micro=1 + alias 1 + chunk 8192；`P11_ATTN_MICRO=0/1/2/3` override；`ALIAS`/`CHUNK` 保持 Phase-55b 語意）；頭檔註解改「default ON = bit 1 only」。
  - `p11_attn_micro.cpp` `micro_flags()`：
    ```cpp
    if (const char* e = std::getenv("P11_ATTN_MICRO")) {
        const int v = std::atoi(e);
        if (v > 0) return v & (kMicroGemmSkip | kMicroChunk16384);
        return 0;            // explicit 0 / <=0 / non-numeric = off (old path)
    }
    return kMicroDefault;    // unset -> 1 (bit 1 only)
    ```
  - **不變**：`micro_alias()`（unset → 1；`P11_ATTN_MICRO_ALIAS=0` 還原 Phase-55 separate alloc layout）、`micro_chunk_override()`（>0 才生效）、`expand_kv/expand_q` kernel、`p10_long_dit.cpp`（`p10_chunk_default`：micro flags active 時 override > bit2 > 8192；`MICRO=0` 唔讀 override；alias 分支 `w.kvc=w.fc1; w.qc=w.fc1+(int64_t)R*2*INNER; w.kvc_aliased=true; g_micro_ok=true`，否則 fail-closed separate alloc；`p10_ws_free`：`if (!w.kvc_aliased) { f(w.kvc); f(w.qc); }`）、validated dense path、`p6_dit.cpp`／`xpu_i8_gemm.cpp`／`fused_prologue_esimd.cpp`。
  - md5：`p11_attn_micro.cpp 078a63e494967905c75e4b125a49fed8 → a16ff95f999ac2be0e1fdd90cac661b8`；`p11_attn_micro.hpp c562e97e24d14d8a9c69c51ea02d421f → 47d1753b339022801293a640d1060190`；`p10_long_dit.cpp 53f5b71f18480dcb304ff926354b3682`（不變）；`src/` 與 `site/phase10/` 同 md5。

### 2.3 build / preflight

- `p82_build.sh`（cwd=/tmp/xuan-xpu-p82；`source /opt/intel/oneapi/setvars.sh`；DNNL_INC/LIB 2026.1）：**libp10dit rc=0、0 errors、4 warnings**（`'main' macro redefined` ×2（p6_dit.cpp:47 ×2）、`self-comparison always evaluates to true` ×2（p10_long_dit.cpp:459）— 同 p74–p81 既有）；**md5 7451dda597980f80c4d8cfe64706d4e7**（1,728,976 B，同 p81 大小）；libp6dit rc=0／0 error／0 warn、md5 667d4b38…。`nm -D`：`p10_forward|p10_reset|p10_attn_bench` 3 個符號、`p11micro::micro_flags/micro_alias/micro_chunk_override` T；ldd libdnnl.so.3 → dnnl 2026.1。objdump：unset 路徑 `mov $0x1,%eax; ret`；env 路徑 `getenv` → `strtol` → `v>0 ? v&3 : 0`。
- `p82_micro_flags_check.py`（ctypes，唔開 GPU handle）：見 §0；log `samples/p82_default_micro/logs/p82_micro_flags_check.log`（ALL TESTS PASSED）；同一 script 對 p81 lib 嘅 default case 係 0（舊行為）→ 對照有效。
- NIMNIM host mirror（`/home/node/.orca/bots/nimnim/xpu-dit-attn-flash/tests/`，原檔唯讀執行）：alias 8/8、micro 4/4、flash 9/9 PASS；md5 不變（e7ea0c0d…／fb5f5895…／e5eb5203…）。註：`test_attn_micro_py.py` t4 的 flag contract 係表達「env 有設」的 table（None→0）；本階段 default 改動對應 lib-level ctypes check（unset→1），測試原檔未改。
- `p82_ws_probe.py`：reset-only（每種 env 一個單 process、開一次 handle、reset S=37740/M=2/chunk 0、mem_info、close；0.02 s reset；冇 forward）：unset/0/1/3c8192 → ws 2,808.2；`=3`（chunk 預設）→ 4,180.3（見 §0）。log `…/logs/p82_ws_probe_*.log`。

### 2.4 runner（`p82_run_cell.sh`）與 env

- `p81_run_cell.sh` 的 copy 小改：`R=/tmp/xuan-xpu-p82`、`--name xuan_p82_$TAG`、leftover 訊息「p82」；env snapshot 同 p81（`P11_ATTN_MICRO`、`P11_ATTN_MICRO_ALIAS`、`P11_ATTN_MICRO_CHUNK`、`P10_VSCALE`、`P10_DUMP_*`、`P10_DBG_LAYER`、`P10_USE_FUSED_KV/MLP`，未設 → `<unset>`）。before gate snapshot（baseline 非全 0 → exit 4 唔跑）、2 s xpu-smi sampler + 2 s host MemAvailable sampler、`timeout -k 45 --signal=INT $TO` 前台跑 p11_run.py（`--stage dit`、`--te-dir $R/te_124f`、1344×768、124f、S=37,740、seed 4242、nlayers 50、`--chunk $CHUNK`、`--dit-lib $R/build/libp10dit.so`）、after snapshot + `RESET_BEFORE/AFTER` 等 gate 行、GATE FAIL → exit 1（不 retry）。
- 這次實際命令（B70，`cwd=/tmp/xuan-xpu-p82`；`P10_VSCALE=0.000244140625` 由 runner export；`P10_USE_FUSED_KV/MLP` 未設＝default 0）：
  - **Run 1**：`env -u P11_ATTN_MICRO -u P11_ATTN_MICRO_ALIAS -u P11_ATTN_MICRO_CHUNK bash ./p82_run_cell.sh p82_default_res8 900 8 res_multistep 0`
  - **Run 2**：`env -u P11_ATTN_MICRO_ALIAS -u P10_USE_FUSED_KV -u P10_USE_FUSED_MLP P11_ATTN_MICRO=3 P11_ATTN_MICRO_CHUNK=8192 bash ./p82_run_cell.sh p82_m3_alias_chunk8192_res8 900 8 res_multistep 0`
  - 第一次 Run 2 指令（`env P11_ATTN_MICRO=3 … -u P11_ATTN_MICRO_ALIAS …`）在 shell 即時失敗（`env: '-u': No such file or directory`），冇建立 run dir、冇開 process、冇 GPU 動作；修正後執行上面 Run 2（見 §0 事故／停止）。
- env_snapshot 實際內容：Run 1 `P11_ATTN_MICRO=<unset> P11_ATTN_MICRO_ALIAS=<unset> P11_ATTN_MICRO_CHUNK=<unset>`、lib md5 7451dda5…、src md5 53f5b71f/a16ff95f/47d1753b、chunk=0（runner 參數）、timeout=900；Run 2 `P11_ATTN_MICRO=3 P11_ATTN_MICRO_ALIAS=<unset> P11_ATTN_MICRO_CHUNK=8192`。
- log 實際：Run 1 `p10 reset S=37740 M=2 chunk=0: 0.02s mem weights/ws/total MiB [18470.8, 2808.2, 21279.1]`（micro flags active、chunk 8192 → ws 2,808.2 MiB）；Run 2 同 [18470.8, **2808.2**, 21279.1]（override 8192 壓過 bit2 16384；alias 生效 staging 被移除）。p10 唔 print micro flags（lib 冇 flag log）→ default=1 的證據＝ ws 2,808.2（＝micro1 級，唔係 micro3 chunk16384 的 4,180.3）＋ latents 相等 ＋ lib-level check。

---

## 3. 結果

### 3.1 全部 GPU runs

| # | tag | env | rc | wall | forward avg | attn / kv / mlp / upload / final / embed | ws p10_mem | VRAM peak | host avail min | latents sha256 | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke | p82_smoke/default_none | 完全不設（default） | 0 | 0.23 s fwd | ms [228.7, 2.8, 8.0, 116.4, 68.4] | — | 28.9 MiB | — | — | vo fa18e5d4…／ao e16c52af… | n/a（ABI smoke） |
| smoke | p82_smoke/m0 | `P11_ATTN_MICRO=0` | 0 | 0.24 s | [234.8, 3.0, 9.1, 120.4, 69.1] | — | 28.9 MiB | — | — | vo fa18e5d4…／ao e16c52af…（同 default 逐 byte） | 同 default bit-identical |
| smoke | p82_smoke/m1 | `P11_ATTN_MICRO=1` | 0 | 0.23 s | [227.0, 2.7, 7.8, 115.9, 68.1] | — | 28.9 MiB | — | — | vo fa18e5d4…／ao e16c52af… | 同 default bit-identical |
| **Run 1** | `p82_default_res8` | **全部 unset（default → micro1 + alias1 + chunk 8192）** | 0 | **214.41 s** | **25,137.2 ms/step（−932.5，−3.58% vs p75 old）** | 16,928.4 / 3,423.6 / 3,409.0 / 38.5 / 82.8 / 177.0 | **2,808.2** | **24,491 MiB** | 27,487 | **a211c114…** | **PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3） |
| **Run 2 (B3)** | `p82_m3_alias_chunk8192_res8` | `P11_ATTN_MICRO=3`、`P11_ATTN_MICRO_CHUNK=8192`、alias unset（=1） | 0 | **214.73 s** | **25,177.2 ms/step**（+40.0 vs Run 1） | 16,960.0 / 3,427.5 / 3,411.6 / 38.7 / 82.7 / 176.5 | **2,808.2** | **24,491 MiB** | 27,391 | **a211c114…** | **PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3） |

（2 個 gated 8-step runs total；smoke 唔計 gated、係單 process ABI smoke ×3；所有 runs 喺 01:49–02:00 CST 之間單獨執行，冇並行。`p10_reset` 0.02 s；load 8.8 s；text_refiner 0.72–0.73 s。）

### 3.2 Run 1（default micro1+alias+chunk 8192）vs Phase 81 B2 / p75 anchors

| cell | forward avg ms/step | Δ vs p75 old | attn avg | kv avg | mlp avg | final avg | embed avg | upload avg | p10 ws MiB | VRAM peak | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p75 old_res8（MICRO=0, chunk 8192, lib 150c75a4） | 26,069.7 | — | 16,857.8 | 3,512.6 | 3,412.6 | 82.7 | 176.6 | 38.4 | 2,808.2 | 24,507 | 221.98 s |
| p75 micro3_res8（MICRO=3, chunk 16384, lib 150c75a4，無 alias） | 25,068.9 | −1,000.8 | 16,843.7 | 3,440.6 | 3,415.0 | 86.7 | 177.7 | 38.4 | 4,852.3 | 26,295 | 213.99 s |
| p81 m1_alias_res8（MICRO=1, alias 1, chunk 8192, lib 7e504f86） | 25,165.5 | −904.2（−3.47%） | 16,943.2 | 3,419.5 | 3,410.7 | 82.1 | 177.0 | 31.3 | 2,808.2 | 24,491 | 214.66 s |
| **p82 default_res8（P11_ATTN_MICRO unset, alias 1, chunk 8192, lib 7451dda5）** | **25,137.2** | **−932.5（−3.58%）** | 16,928.4 | 3,423.6 | 3,409.0 | 82.8 | 177.0 | 38.5 | **2,808.2** | **24,491** | 214.41 s |

- 8-step forward ms：`[25147.3, 25073.7, 25127.9, 25146.1, 25157.6, 25157.3, 25152.4, 25135.5]`（min 25,073.7／max 25,157.6，range 83.9 ms＝±0.17%）。對 p81 B2 的 per-step 差喺 −92…+72 ms（全部噪音級）；**與 Phase 81 B2（25,165.5、24,491 MiB、bit-identical）一致**（forward −28.3 ms、VRAM 同 24,491、latents 同 sha256）。
- attn／kv／mlp／final／embed／upload 逐項對 p81 B2：attn −14.8、kv +4.1、mlp −1.7、final +0.7、embed 0.0、upload +7.2（＝step0 89.1 vs 88.5）→ 全噪音級。
- **latents**：sha256 `a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0`；`latents_cmp_vs_p75_old_res8.json`：video/audio bit_identical=true、relL2 0.0、cos ≈1.0、max_abs_diff 0.0、finite；`latents_cmp_vs_p81_b2.json` 同（bit_identical、relL2 0.0）。**default 8-step bit-identical。**
- **VRAM**：peak 24,491 MiB（avg 23,006.7；top3 24,299/24,439/24,491）→ **≤25.0 GiB（25,600）✓、<28 GiB ✓**；同 p81 B2 的 24,491；vs p75 old_res8 24,507（−16）；vs p75 micro3 26,295（−1,804）。
- host avail min 27,487 MiB（max 28,982）、power peak 395 W（avg 350.5）、core 69 °C／mem 76 °C、util peak 100%（avg 95.9%）；healthy 3→3、resets/oops/oom/zombies 0→0。

### 3.3 Run 2（B3：`P11_ATTN_MICRO=3` + `P11_ATTN_MICRO_CHUNK=8192`，alias default 1）

| cell | forward avg ms/step | Δ vs Run 1 | attn avg | kv avg | mlp avg | final avg | embed avg | upload avg | p10 ws MiB | VRAM peak | avg VRAM | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **p82 m3_alias_chunk8192_res8** | **25,177.2** | **+40.0（+0.16%，噪音）** | 16,960.0 | 3,427.5 | 3,411.6 | 82.7 | 176.5 | 38.7 | **2,808.2** | **24,491** | 23,251.9 | 214.73 s |

- 8-step forward ms：`[25200.0, 25135.8, 25177.9, 25190.5, 25182.8, 25188.1, 25186.1, 25156.7]`（min 25,135.8／max 25,200.0）。比 Run 1 慢 40.0 ms/step（attn +31.6、kv +3.9、mlp +2.6、upload +0.2）→ **chunk 8192 下 bit2 冇速度收益（同 micro1 無分別，噪音內）**；Run 2 係本時段第二個 run（GPU 溫度／時鐘狀態同 Run 1 類同：core 69、mem 76、util avg 95.9%）。
- **latents**：sha256 `a211c114…` ＝ Run 1 ＝ p81 B2 ＝ p75 anchors（`cmp` 0 byte、`latents_cmp_vs_p82_default_res8.json`／`latents_cmp_vs_p75_micro3_res8.json`：bit_identical=true、relL2 0.0、cos 1.0、max_abs 0.0、finite）。**micro3+alias（chunk 8192）8-step bit-identical。**
- **VRAM**：peak 24,491 MiB（top3 24,299/24,439/24,491；avg 23,251.9）→ ≤25.0 GiB ✓；**同 Run 1／p81 B2 的 24,491（因為 chunk 8192，ws 2,808.2 MiB；唔係 chunk 16384 的 4,180.3）**。與 p75 micro3_res8 無 alias（26,295）比：−1,804。host avail min 27,391（max 29,083）、power peak 403 W（avg 353.5）、core 69／mem 76 °C、util peak 100%（avg 95.9%）；healthy 3→3、resets/oops/oom/zombies 0→0；0 事故。
- **micro3 + chunk 16384（`P11_ATTN_MICRO=3` 唔設 CHUNK、alias default 1）8-step 未跑**：本階段只有 p81 1-step micro3+alias（25,145 MiB）同 ws probe（4,180.3）；預期 8-step ~25.6 GiB 級（p75 26,295 − alias 672）、餘量薄（<28 GiB 但 >25.0 GiB）→ 留 Phase83 如需考慮；本階段刻意選 chunk 8192 保守走法（VRAM 同 micro1）以確保 B3 唔會撞 28 GiB。

### 3.4 gates / 健康

- 每個 gated run：`gate.log` 有 baseline 與 after snapshot（engine_resets/oops/oom/zombies/healthy/avail_mib/uptime/xpu-smi stats/xpu-smi ps nodata/leftover p82 python）；2 個 run 全部 **GATE PASS**（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、run.log 有「stopping after latents」）。
- after：每次 GPU 回 idle 228 MiB（xpu-smi stats after 快照 current 228；mon 最後 sample 415 係短暫殘留）、冇殘留 p11_run process（leftover=0）、xpu-smi ps nodata=1。
- 收尾（18:01Z／02:03 CST）：resets 0 / Oops 0 / OOM 0 / zombies 0 / healthy 3 / GPU idle 228 MiB / util 0 / power 60–61 W / core 47 °C / mem 56 °C / host avail 28,616–28,922 MiB / uptime 13:07–13:09（連續、冇 reboot）/ leftover 0。**0 事故、0 retry、0 segfault/timeout/reset/Oops/OOM/SSH hang。**
- 安全：每次單 process／單 handle／單 queue；timeout 900 s INT + 45 s grace（實際 wall 214.4／214.7 s）；單一 xpu-smi 2 s sampler；VRAM <28 GiB 全程（max 24,491）；host RAM headroom（avail min 27,391）；冇改 owner/系統/容器；冇開 `P10_USE_FUSED_KV/MLP`；冇改 validated dense path；冇 commit。

---

## 4. 限制 / 注意

1. **default 切換只在 lib（`p11_attn_micro.cpp` `micro_flags()` unset → `kMicroDefault = 1`）**：任何用 p82 lib 的 caller（p11_run.py/runner/production launcher）唔設 env 就係 micro1 + alias 1 + chunk 8192；無 runner/production script 要改（`p11_run.py` 本來就唔讀 `P11_ATTN_MICRO`）。如要完全還原 Phase-55 off 路徑：`P11_ATTN_MICRO=0`（bit-identical，ls 舊 ws 2,808.2 同 old path 一樣）。`P11_ATTN_MICRO_ALIAS=0` 會還原 separate alloc（ws +336 MiB 級、VRAM 升回 p74 級；未在本階段 B70 重測，由 Phase81 host mirror t5b/t7 覆蓋）。
2. **p10 冇 micro flag 的 log**：default=1 生效的證據係 (a) lib-level ctypes check（unset → 1、alias 1、chunk_override 0）、(b) reset-only ws probe（unset → 2,808.2＝chunk 8192；`=3` 無 override → 4,180.3）、(c) Run 1 的 ws 2,808.2 同 forwarding 25,137.2／latents a211c114…＝p81 B2 micro1。**冇在 log 直接 print `micro_flags()`**（可加但本階段冇改 p10_long_dit.cpp，保持唯一改動在 p11_attn_micro）。如要 log 級證據可喺 `p10_reset` 加一行（建議 Phase83）。
3. **B3 用 chunk 8192（`P11_ATTN_MICRO_CHUNK=8192`）**：唔係 chunk 16384 → 測到的是 micro3+alias **chunk 8192** 8-step（bit-identical、VRAM 24,491 同 micro1、速度同 micro1 無分別、+40 ms＝噪音）。**chunk 16384（bit2）8-step 仍未有 B70 實測**；預期 ~25.6 GiB 級、餘量薄且 >25.0 GiB → 唔建議做 default；如要收割 p74 的 ~0.15 s/step chunk 16384 好處，Phase83 要先做 1-step + 8-step（VRAM 須 ≤25.0 GiB）＋ bit-identical 確認，否則維持 chunk 8192。
4. **tiny-S smoke 的 p81↔p82 跨 lib payload 唔逐 byte 一致**（p81 `out/p81_smoke/m0` vo fcc3f929…；p82 default/m0/m1 vo fa18e5d4…；連 p81 自己的 `out/smoke_m0`（19:03）同 `p81_smoke/m0`（01:28）都唔同）→ smoke ABI 路徑（S=128、50 layers、`attn_bench` 等）對 lib／時間唔係 bit 可重現的（可能同 kernel JIT／sidecar 降級／uninit 有關）；本階段 p82 三個 env 喺同一 lib 下逐 byte 一致（default ≡ m0 ≡ m1）；**唔可以拿 smoke 做 parity gate；真 gate 係 8-step latents sha256 a211c114…**。此次冇時間深挖該 sm_abi 差異（唔影響 full-cell）。
5. **1-step／8-step 的 VRAM 峰唔可以逐 MiB 比**（p81 §4.3 註）：本階段 Run 1 / Run 2 peak 都係 24,491（同 p81 B2），avg 23,006.7／23,251.9；Run 1 的 top3 24,299/24,439/24,491 同 p81 B2 top3 24,299/24,299/24,491 同級。
6. 本階段**沒有**做 VAE stage（`--stage dit` 只做 DiT）→ 唔係 end-to-end（TE→mp4）；冇 P10_DUMP_QKVROPE dump（同 p74 已証 Q/V 欄 bit-identical；本階段檔級 sha256 bit-identical 已更強）。
7. 本階段只做 **B70 一次 / 每個 cell 一次**（冇重複 run）→ repeatability 由 p75（old/micro3）、p81 B2、p82 Run 1/2 同級佐證（default 8-step 同 p81 B2 差 −28.3 ms＝噪音內）。
8. **micro3 作 default 的取捨**：p81 建議 micro3+alias 作速度選項；本階段 B3（chunk 8192）顯示 micro3 同 micro1 速度無分別（噪音內）→ **micro3 暫時冇可證實的額好處，反而有 bit2/ chunk 16384 的 VRAM 代價**；default 維持 **micro1** 最穩。若未來要 micro3，建議 `P11_ATTN_MICRO=3` + `P11_ATTN_MICRO_CHUNK=8192`（＝Run 2；bit-identical、VRAM 同 micro1）或做 chunk 16384 8-step 驗證。
9. **本階段唯一兩次 GPU gated runs 之間冇其他 GPU 工作**；`p82_ws_probe.py` 係 reset-only（開 handle + p10_reset + mem_info，0.02 s，冇 forward）5 次單 process，同 smoke 3 次一樣唔屬 gated cell。
10. `every/`（worktree 未追蹤，前階段已有）與本階段無關，未動。

---

## 5. 檔案 / 交接

- `XPU_PORT_PHASE82.md`（本檔）。
- `xpu/phase82/patches/`：`README.md`、`p82_p11_attn_micro_default1_all.patch`（md5 a2e847bd…）、`p82_build.sh`(/`.diff`)、`p82_run_cell.sh`(/`.diff`)、`p82_mon_summ.py`(/`.diff`)、`p82_micro_flags_check.py`、`p82_ws_probe.py`。
- `samples/p82_default_micro/`：`README.md`、`logs/`（build logs、micro_flags check、smoke logs、ws probe logs、health snapshots）、`runs/p82_default_res8/`、`runs/p82_m3_alias_chunk8192_res8/`（env_snapshot、gate.log、run.log、rc.txt、wall.txt、mon_summary.json、out/timings_dit.json、latents_cmp_*.json）。
- B70 `/tmp/xuan-xpu-p82` 保留（build/src/site/runs full logs+latents、p82_pre、scripts）；`/tmp/xuan-xpu-p81`、`/tmp/xuan-xpu-p75`…保留未改。**未 commit。**
- 下一步（Phase83）：M1.4 VAE profiling/ndhwc/大 tile；M2 xuan-serve/Plato；M3 Spectral/Cache；M4 XeTLA；（可選）micro3+alias chunk 16384 8-step VRAM 驗證、p10_reset 加 micro flags log、smoke ABI 跨 lib 差異深挖。
