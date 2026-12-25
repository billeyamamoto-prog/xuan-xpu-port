# XPU 第七十五階段：8-step full-cell A/B（P11_ATTN_MICRO=0 vs 3）確認 VRAM/parity/end-to-end timing

日期：2026-12-25（CST 19:27–19:40；UTC 11:27–11:40）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p75`（**保留**）· `/tmp/xuan-xpu-p74`（**未改、保留**）· bot-2 / NIMNIM 原檔未改 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · B70 保持開機（全程冇 reboot）· 未 commit。
環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、dnnl 2026.1.1、owner venv torch 2.15.0+xpu（python 3.12.3）、xpu-smi 2.2.0、uptime 6:33→6:44（同 12:54 +08 開機次數連續）。

**本階段一句話**：由 `/tmp/xuan-xpu-p74` `cp -a` 到 `/tmp/xuan-xpu-p75`（libp10dit.so md5 `150c75a4…` 照用、冇重 build；TE 快取 `te_124f` 照用；work/xpu 的 `phase11/p11_run.py` 5e63083b… 照用），用 p52/phase11 慣例做 **完整 8-step cell**（1344×768、124f、S=37,740、res_multistep 8 steps、seed 4242、`P10_VSCALE=2^-12`、`--stage dit`、單 process/單 handle/單 queue、timeout 900 s INT + 45 s grace）：**old（`P11_ATTN_MICRO=0`, chunk 8192）forward avg 26,069.7 ms/step**（attn 16,857.8 / kv 3,512.6 / mlp 3,412.6 / final 82.7 / embed 176.6 / upload 38.4；DiT wall 221.0 s：load 8.86、refiner 0.72、sampler 211.33）；**micro=3（`P11_ATTN_MICRO=3`, chunk 0→lib default 16384）avg 25,068.9 ms/step → −1,000.8 ms/step（−3.84%）**（attn 16,843.7 / kv 3,440.6 / mlp 3,415.0 / final 86.7 / embed 177.7 / upload 38.4；DiT wall 213.0 s：load 8.87、refiner 0.73、sampler 203.38）。**兩個 run 的 final_latents.pt 逐位元組相同（sha256 a211c114… 相同；video/audio `bit_identical=true`、relL2 0.0、cos 1.0、max_abs 0.0、finite）**；**兩者 GATE PASS**（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）。**VRAM peak micro3 26,022 MiB（<28 GiB；+1,704 MiB vs old 24,318）**、host avail min 27,319 MiB、power peak 403 W、core temp ≤70 °C、mem temp 76 °C。**0 事故、0 retry、2 個 gated run only**。**對 omni cold 23.0–23.6 s/step（avg 23.045）：old 仍慢 13.1%，micro3 仍慢 8.8%**。**default 仍然 `P11_ATTN_MICRO=0`**（唔硬開；需要 coordinator/owner 決定 + 剩餘 gap 靠 fused KV/MLP on p10 等）。**VAE stage 沒有在 p75 重跑**（見 §4 限制）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 255）** | (1) 由 p74 copy 到 p75、確認 p10/libp10dit.so/TE/p11 runner、full-cell 範圍；(2) 最多兩個 gated 8-step runs（old 後 micro=3）、timeout 900–1200 s INT + 45 s grace、single process/queue/handle、monitor + gate、parity vs old、VRAM/host/power/temp、收尾 health；(3) `XPU_PORT_PHASE75.md`、`xpu/phase75/patches/`、`samples/p75_fullcell/`；不 commit。 |
| **p75 tree** | `cp -a /tmp/xuan-xpu-p74 /tmp/xuan-xpu-p75`（保留原 tree、唔改 p74）：`build/libp10dit.so` md5 **150c75a4328a8e4c0dbdde18f93ca816**（同 p74；**冇重 build**——p74 的 build 係同一份 source/flag，byte 級相同 copy）、`build/libp6dit.so` 667d4b38…、`site/phase10/p10_long_dit.cpp` 4bb0b243…、`site/phase10/p11_attn_micro.{cpp f75886aa…, hpp a3bd3f3c…}`、`te_124f/{cond.bf16 fdd65448…, cond_meta.json d700fb8c…, text_tags.i32 9045d1fc…}`（md5 全部對 p74/p11）、`work/xpu/{phase11/p11_run.py 5e63083b…, phase8/p8_run.py 524e57e2…, phase8/p8_te.py cd0f7150…, phase6/p6_layout.py b1218f16…}`；`runs/` 清空後由 p75 的 2 個 run 重新 populate。見 §2。 |
| **runner** | 新 `p75_run_cell.sh` = `p74_run_cell.sh` 的 copy 小改：R=/tmp/xuan-xpu-p75、default steps 8/chunk 0、`--name xuan_p75_<tag>`；cell 不變（同 p52/phase11 慣例）（`p11_run.py --stage dit --te-dir $R/te_124f --out-dir $RUN/out --frames 124 --width 1344 --height 768 --steps 8 --sampler res_multistep --seed 4242 --nlayers 50 --chunk <8192|0> --dit-lib $R/build/libp10dit.so`），`P10_VSCALE=0.000244140625` export；timeout 900 s + 45 s grace（`timeout -k 45 --signal=INT`）；before/after gate snapshot + 2 s xpu-smi sampler + host_mem sampler；不 retry。另有新 `p75_env_snapshot.sh`（read-only pre/post snapshot）及 `p75_mon_summ.py`（mon.log → peaks）。diff 見 `xpu/phase75/patches/p75_run_cell.sh.diff`。 |
| **cell 範圍** | **DiT stage only**（`--stage dit`：text cond（TE cache，冇重跑 TE）→ DiT load → text refiner → embed → 8× sampler step（每個 step = embed + upload + 50-layer chunked forward + final layer）→ final_latents.pt + timings_dit.json；process exit 後權重 free）。**VAE stage 唔在 p75 做**：p75 tree 冇 VAE libs/scripts（同 p74）；`/tmp/xuan-xpu-p74` 已有 `final/`（phase10/phase6/src）但冇 VAE 需要的 ComfyUI VAE 路徑檔案（在 owner 模型 `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/`，`p11_run.py --stage vae` 直接用 owner venv + vendor ComfyUI 讀取，唯讀）；p75 冇重跑 VAE stage（見 §4 限制 4；p11 res8 的 VAE stage：video decode 55.37 s、audio decode 1.78 s、mux 1.81 s、vae stage total 67.96 s，VRAM peak ~6.3 GiB）。**唔係 end-to-end（TE→mp4）**：係 DiT stage 的 8-step full cell；「end-to-end timing」欄位見 §3.1 的 DiT stage total/load/refiner/sampler。 |
| **preflight / baseline** | 11:27:56Z snapshot：resets 0、oops 0、oom 0、zombies 0、healthy 3、avail 29,150 MiB、GPU idle 228 MiB / util 0 / power 58 W / temp 42 °C、uptime 6:33、load 0.14；`xpu-smi ps` No data；leftover p11_run python=0；/tmp/xuan-xpu-p75 & p74 both exist。run 內 baseline 同樣 clean（resets/oops/oom/zombies = 0）。 |
| **old（`P11_ATTN_MICRO=0`，chunk 8192）** | **rc=0、wall 221.98 s；forward avg 26,069.7 ms/step**（forward ms [26084.7, 26002.1, 26057.2, 26085.1, 26083.1, 26090.8, 26094.4, 26060.2]；min 26,002.1 / max 26,094.4，range 92 ms = ±0.18%）；**attn avg 16,857.8**（[16720.8, 16837.1, 16877.4, 16888.5, 16883.2, 16888.7, 16899.4, 16867.1]）／**kv avg 3,512.6**／**mlp avg 3,412.6**／final avg 82.7／embed avg 176.6／upload avg 38.4；**DiT stage wall 221.0 s**（load 8.86、text_refiner 0.72、sampler 211.333 s；p10_reset 0.016 s）；p10_mem [18470.8, 2808.2, 21279.1] MiB。 |
| **micro=3（`P11_ATTN_MICRO=3`，chunk 0→16384）** | **rc=0、wall 213.99 s；forward avg 25,068.9 ms/step**（forward ms [25092.7, 25029.9, 25076.0, 25087.9, 25083.7, 25077.5, 25066.8, 25036.9]；min 25,029.9 / max 25,092.7）；**−1,000.8 ms/step（−3.84%）**；**attn avg 16,843.7**（−14.1 ms，−0.08%）／**kv avg 3,440.6（−72.0 ms，−2.05%）**／**mlp avg 3,415.0（+2.4 ms，噪音）**／final avg 86.7（+4.0，+4.8%）／embed avg 177.7／upload avg 38.4；**DiT stage wall 213.0 s**（load 8.87、refiner 0.73、sampler 203.378 s；p10_reset 0.037 s）；p10_mem [18470.8, 4852.3, 23323.1] MiB（ws +2,044.1 MiB）。per-step 對 old 的差 [−992.0, −972.2, −981.2, −997.3, −999.4, −1013.3, −1027.5, −1023.3] ms — 8 個 step 全部快。 |
| **parity（8-step final latents）** | `p74_latent_cmp.py`：**video_latent `bit_identical=true`、relL2 0.0、cos 1.0、max_abs_diff 0.0、finite_a/b true、rms_a=rms_b 1.1462643724389354**；**audio_latent `bit_identical=true`、relL2 0.0、cos 1.0、max_abs_diff 0.0、finite true、rms 0.5106080033499543**；**兩個 `final_latents.pt` 檔案 sha256 完全相同 a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0、`cmp` byte-identical** → **確認 bit-identical 到 8-step**（與 p74 1-step 相同結論；per-column independence + chunk invariance 在 full cell 成立）。note：video/audio rms 與 p74 1-step 的 rms（2.206/0.264）唔同係因為 8-step 最後 sigma 0 的 denoise 完（res_multistep 最後一步係 x_v − sigma·mv 後 rms 1.146），唔係 parity 問題——p74 anchor 係 1-step 只做 sigma 1.0→0.0 的直接帶；本 run 已在同 cell 同 seed 下 self-consistent。 |
| **VRAM（sampler peak，2 s xpu-smi）** | **old 24,318 MiB**（flat 23,608 喺 load 後、sampling 期間 24,129–24,222，單次 spike 24,315/24,318）；**micro3 26,022 MiB**（flat 25,626、spike 25,720/25,813/25,961/26,022；**+1,704 MiB**；<28 GiB ✓；餘量 ~2.0 GiB）；micro3 p10 ws 4,852.3 MiB（同 p74 1-step 一樣，8-step 冇多 `kvc/qc` 之外的 buffer）；host MemAvailable min old 27,421 MiB / micro3 27,319 MiB（全程 >27 GiB；host RAM total 31,852 MiB）；power peak 401 / 403 W（avg 350.6 / 352.5）；GPU core temp peak 69 / 70 °C、mem temp 76 / 76 °C；util peak 100%（avg 95.9 / 95.5%）。 |
| **gates / health** | 兩個 run 都 **GATE PASS**（rc=0、latents stop line present、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）。收尾（11:38:19Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3、GPU idle 228 MiB / util 0 / 58 W / 44 °C、avail 29,115 MiB、uptime 6:44（連續）、leftover p11_run python=0、/tmp/xuan-xpu-p75 & /tmp/xuan-xpu-p74 exist。**0 事故**（冇 segfault/timeout/engine reset 0→1/Oops/OOM/SSH hang）、**0 retry**、**2 個 gated run only**、單 process/queue/handle、timeout 900 s INT + 45 s grace（實際 222.0 / 214.0 s）、單一 xpu-smi sampler（2 s）、before/after gate。 |
| **vs omni（cold progress-bar 23.0–23.6 s/step，avg 23.045）** | **old 26.070 s/step → 仍慢 +13.1%**（Phase 52 係 11–15%）；**micro3 25.069 s/step → 仍慢 +8.78%**（同 p74 1-step 結論一致）；**剩餘 ~2.02 s/step（~8.8%）**。**未關閉**；剩餘 gap 在 (a) closed sidecar（score/softmax 內部，~0.3–0.5 s）、(b) fused KV/MLP 未接上 p10（kv 3.44 s、mlp 3.42 s）、(c) R=8192 vs 16384 chunk 的 workspace/流水、(d) q-pass/側路其他 overhead（forward 26,070 − attn 16,858 − kv 3,513 − mlp 3,413 = ~2,287 ms/step 「other」；p74 的 ~2.3 s 級其他成本）。omni warm 唔有效（cache hit），只有 cold progress-bar 近似 → 對照係近似（唔同 stack：CUTE_BHLD_D128）。 |
| **決議 / 推薦** | **保持 default `P11_ATTN_MICRO=0`**（唔硬開）：micro=3 係 bit-identical、8-step 全程 −1.00 s/step（−3.84%）、VRAM 26,022 < 28 GiB 但餘量只剩 ~2.0 GiB（old 24,318 → +1.7 GiB；8-step 冇再升，spike 是 per-step allocator）、host avail min 27,319；**要改 default 需要 coordinator/owner 決定**（micro flag 係 process-global env 每次 call 讀；alloc fail-closed 已安全；owner 可接受 VRAM 餘量 ~2 GiB）；**未把 default 改動**（本階段只做 validation）。**尚未**：fused KV/MLP on p10、R=8192 end-to-end、closed sidecar residual、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。 |

---

## 1. 背景 / 本階段目標（item 255）

- Phase 74 完成（`XPU_PORT_PHASE74.md`、`xpu/phase74/patches/`、`samples/p74_attn_micro/`、`/tmp/xuan-xpu-p74` 保留、未 commit）：由 worktree phase10/11 + Phase-11 TE cache 重建 p10 tree，adapt NIMNIM micro patch（移除 4 段 flash context），libp10dit.so rc=0（md5 150c75a4）；四個 gated 1-step cells：micro=0 26,092.0 ms、micro=1 25,216.0 ms（−3.36%）、micro=2 25,997.4 ms（−0.36% noise）、micro=3 25,066.0 ms（−1,026 ms、−3.93%）；attn 16,724/kv 3,491/mlp 3,431；全部 latents bit-identical；Q-col bit-compare 一致；四個 run GATE PASS、resets/Oops/OOM/zombies 0→0、healthy 3；VRAM peak 23,795–25,812 MiB；host avail min 27,155 MiB；power≤383 W、temp≤64 °C。default 保持 `P11_ATTN_MICRO=0`。**只做過 1-step，未做 8-step full cell / VRAM 確認。**
- 本階段目標：p75 copy + 8-step full-cell runner；最多兩個 gated 8-step runs（先 old `P11_ATTN_MICRO=0`，後 micro=3）確認 VRAM/parity/end-to-end timing；`XPU_PORT_PHASE75.md`、`xpu/phase75/patches/`、`samples/p75_fullcell/`；保持開機、不 commit、不 retry。
- 安全規則：baseline reset=0/Oops=0；單 process/queue/handle；timeout 900–1200 s INT + 45 s drain grace；VRAM<28 GiB；host RAM 31 GB headroom；模型/owner 唯讀；不改 owner/系統/容器；**任何 kernel launch ≤98,304 WI**（p11_attn_micro 唔變，2×98,304 WI grid-stride；見 p74 §2.3）。

---

## 2. 設定（p75 tree / runner / 範圍）

### 2.1 `/tmp/xuan-xpu-p75` 內容

- `cp -a /tmp/xuan-xpu-p74 /tmp/xuan-xpu-p75`；`rm -rf /tmp/xuan-xpu-p75/runs/*`（p74 的 4 個 step1 run dirs 唔帶過來；p74 tree 的 runs 未改）；再放入 `p75_run_cell.sh`、`p75_env_snapshot.sh`、`p75_mon_summ.py`；`logs/` 新 baseline/after/final snapshot、build logs（p74 的 build logs 一齊 copy 過來）。
- **無 rebuild**：`build/libp10dit.so` md5 **150c75a4328a8e4c0dbdde18f93ca816**（同 p74；`md5sum` 對過 p74 build 一樣 `150c75a4…`）、`build/libp6dit.so` 667d4b389fc8a1f6a28c1b02079a6cec；`site/phase10/p10_long_dit.cpp` 4bb0b243…；`site/phase10/p11_attn_micro.cpp` f75886aa…；`p11_attn_micro.hpp` a3bd3f3c…。build 係 p74 在同一部 B70、同一 source/flag/compiler 下得出；p75 係 byte 級 copy，**唔需要重編**（source 冇改）。記錄：來源 = Phase 74 的 adapted patch build（見 `xpu/phase74/patches/`）。
- TE：`te_124f/{cond.bf16 fdd65448f33acb0839567581481fdfb6, cond_meta.json d700fb8cf4f8eb275158d7c2253b1406, text_tags.i32 9045d1fc4be348f1e072061ffa2a8738}` — md5 同 p74/p11 的 TE 快取（**冇重跑 TE**；TE 冷啟動 ~28.5 s 參考，唔需要）。
- work/xpu：`phase11/p11_run.py` 5e63083b…、`phase8/p8_run.py` 524e57e2…、`phase8/p8_te.py` cd0f7150…、`phase6/p6_layout.py` b1218f16…（同 worktree；p11 runner 行為同 Phase 11/52/54；`--stage dit` 的 `--chunk` 語義：`--chunk 0` = library default（micro bit2 開時 16384）；`--chunk 8192` explicit）。
- p75 tree 的 `/tmp` 另外保留 `p74_*` 舊 helpers（p74_smoke.py、p74_latent_cmp.py、p74_build.sh、p74_run_cell.sh、dump_*、out/*smoke*、final/、nimnim*、site/、src/、te.tgz、p74_site.tgz）——冇改。
- **p74 tree 未改**（只用 `cat`/`cp -a` 讀取；md5 對過；p74 的 runs/ 4 個 step1 dir 仍在）。
- p75 tree 大小 45 MB（copy 之後、runs + snapshots 後）；p74 72 MB。

### 2.2 runner（`p75_run_cell.sh`；`xpu/phase75/patches/p75_run_cell.sh.diff`）

- 用法：`bash ./p75_run_cell.sh <tag> <timeout_s> <steps> <sampler> <chunk>`；env `P11_ATTN_MICRO`（0 或 3）、`P10_VSCALE`（runner export default 0.000244140625 = 2^-12）、`PYTHONUNBUFFERED=1`。
- 這次實際命令（B70）：
  - `P11_ATTN_MICRO=0 bash ./p75_run_cell.sh old_res8 900 8 res_multistep 8192` → `old_res8`
  - `P11_ATTN_MICRO=3 bash ./p75_run_cell.sh micro3_res8 900 8 res_multistep 0` → `micro3_res8`（chunk 0 → lib default：micro bit2 開 → 16384；`p10_reset` log 顯示 `chunk=0`，與 p74 1-step 相同；micro_flags bit1|bit2 = 3 → GEMM column skip + chunk 16384）
- 內部：before snapshot（resets/oops/oom/zombies/healthy/avail/uptime/xpu-smi stats/xpu-smi ps/leftover python）→ 若 baseline 唔係全 0 → exit 4 唔跑；2 s xpu-smi sampler（`mon.log`）+ 2 s host MemAvailable sampler（`host_mem.log`）背景；`timeout -k 45 --signal=INT 900` 前台跑 `p11_run.py ... --name xuan_p75_<tag>`（`--stage dit`，`--out-dir $RUN/out`）；寫 rc/wall；after snapshot + `RESET_BEFORE/AFTER` 等 gate 行；gate = resets/oops/oom/zombies before==after 且 rc==0 且 run.log 有 "stopping after latents"；否則 GATE FAIL exit 1（不 retry）。
- 注意：`p75_env_snapshot.sh` 一開始寫 `.out` 到 cwd（因為 `tee "$LABEL.out"` 用 cwd），第一次呼叫時 `.out` 落在 `/tmp/xuan-xpu-p75/` 根（已移到 `logs/`）；之後 script 改成接受 outdir（已上傳、md5 1032c225…）。`p75_mon_summ.py` 從 `mon.log` 每 RAW block 的 `GPU Memory Used (MiB) Tile 0: avg: X, min: Y, max: Z` 取 max 做 peak、`GPU Power (W) ... max:`、core/mem temp `max:`、`GPU Utilization (%) Tile 0: N`；host_mem.log 取 avail min。peak 值經由 raw `mon.log` 逐行驗證（old 24,318 @ idx 51/sample 98；micro3 26,022 @ idx 16/sample 95）。
- 冇額外 smoke/preflight 在 p75 做（p74 已做 tiny-S smoke + Q-col dump；本階段時間用來做兩個 8-step run；env 檢查只做 read-only snapshot 和 p75 tree md5 比對）。

### 2.3 p10 VSCALE / 其他 env

- `P10_VSCALE=0.000244140625`（2^-12）：同 Phase 11/52/54/74（S=37,740；P10 vscale default 2^-3 在真實 cond 下會 overflow，見 Phase 11）。
- `P10_ATTN_VARIANT` 未設（同 p74）；`P11_ATTN_MICRO` 係唯一分組變數。`P11_ATTN_BACKEND` 相關環境唔存在於本 p10 tree（adapted patch 已移除 flash context）；p74 的 old path = sidecar old fn()。

---

## 3. 結果

### 3.1 兩個 8-step gated runs（1344×768、124f、S=37,740、res_multistep 8 steps、seed 4242、TE cache、`--stage dit`、`P10_VSCALE=2^-12`、單 process/handle/queue、timeout 900 s INT + 45 s grace）

| run（tag） | env / chunk | rc / wall | forward avg ms（min–max） | attn / kv / mlp avg（ms） | final / embed / upload avg | DiT stage（load / refiner / sampler, s） | p10_mem（weights/ws/total MiB） |
|---|---|---|---|---|---|---|---|
| **old_res8** | `P11_ATTN_MICRO=0`，chunk 8192 | rc 0 / **221.98 s** | **26,069.7**（26,002.1–26,094.4） | 16,857.8 / 3,512.6 / 3,412.6 | 82.7 / 176.6 / 38.4 | **221.0**（8.86 / 0.72 / 211.33） | 18470.8 / 2808.2 / 21279.1 |
| **micro3_res8** | `P11_ATTN_MICRO=3`，chunk 0→16384 | rc 0 / **213.99 s** | **25,068.9**（25,029.9–25,092.7） | 16,843.7 / 3,440.6 / 3,415.0 | 86.7 / 177.7 / 38.4 | **213.0**（8.87 / 0.73 / 203.38） | 18470.8 / 4852.3 / 23323.1 |
| **delta（micro3−old）** | — | −7.99 s | **−1,000.8 ms（−3.84%）** | −14.1（−0.08%）/ **−72.0（−2.05%）** / +2.4（+0.07%） | +4.0 / +1.1 / 0.0 | −8.0（−0.0 / +0.0 / −7.96） | ws +2,044.1 |

per-step 明細（forward ms）：
- old：`[26084.7, 26002.1, 26057.2, 26085.1, 26083.1, 26090.8, 26094.4, 26060.2]`
- micro3：`[25092.7, 25029.9, 25076.0, 25087.9, 25083.7, 25077.5, 25066.8, 25036.9]`
- 差（micro3−old）：`[−992.0, −972.2, −981.2, −997.3, −999.4, −1013.3, −1027.5, −1023.3]` — 全部 8 個 step 都係 −0.97 到 −1.03 s；step 0 冇特別（−992，同其他 step 同級）。**穩定性非常好**（old range 92 ms、micro3 range 63 ms；step-to-step 喺 run 內方差 ~30 ms）。 

per-step attn / kv / mlp：
- old attn `[16720.8, 16837.1, 16877.4, 16888.5, 16883.2, 16888.7, 16899.4, 16867.1]`；micro3 attn `[16740.9, 16842.2, 16867.8, 16875.7, 16854.3, 16876.9, 16860.2, 16831.4]`（差值 ±40 ms，平均 −14.1 ms；step 0 old 特別低 16,720 係 warm-up/clock boost 級；attn 唔應受 micro 影響（micro 唔改 sidecar）→ 呢 −14 ms 係噪音級）。
- old kv `[3609.0, 3492.0, 3494.4, 3499.1, 3499.7, 3505.4, 3502.0, 3499.2]`；micro3 kv `[3495.3, 3424.5, 3430.7, 3435.2, 3442.3, 3429.9, 3432.4, 3434.1]`（步 1–7 平均差 −66.1 ms；step 0 差 −113.7，可能係 step-0 warm 的 KV 初始化差；平均 −72.0）。→ **kv 的節省大約 −66 到 −72 ms/step**，同 p74 1-step 的 kv 3509–3491（−108.5 ms）方向一致（1-step 的 old kv 3,619 同 8-step old step 0 3,609 相同——step-0 KV 係最貴，同 p74 1-step 是 step-0）。
- old mlp `[3435.8, 3395.1, 3405.7, 3415.8, 3415.2, 3411.7, 3407.1, 3414.1]`；micro3 mlp `[3436.1, 3402.6, 3413.8, 3412.6, 3423.4, 3409.1, 3412.8, 3409.3]`（平均差 +2.4 ms，噪音）。
- **其他（forward − attn − kv − mlp）**：old avg **2,286.7 ms/step**；micro3 avg **1,369.7 ms/step** → **−917 ms/step**。即係：**−1,001 ms 的節省主要（約 −917）係落喺「other」而非 ms[] 細項**（同 p74 結論一致：ms[] 只有 attn/kv/mlp；「other」= q-pass 的 out-proj/rope/gather part、final 之外的其他 block 成本、GEMM 周邊、scheduler owner wait 等）；**kv 細項 −72 ms**（−2.05%）。micro 的 qkv-GEMM column skip 嘅節省主要就係喺 other 嘅 qkv GEMM 時間（qkv GEMM 唔在 ms[] 三項內；attn ms 係 sidecar attention kernel；mlp ms 係 MLP GEMM）。p74 1-step 的「other」= 26,092 − 16,718 − 3,619 − 3,434 = 2,321 ms；micro3 1-step other = 25,066 − 16,724 − 3,491 − 3,431 = 1,420 ms → 差 −901 ms（同 8-step 的 −917 一致）→ **好一致**：micro 的節省 ~0.9 s 是 qkv-GEMM 的 column skip（唔入 ms[]）+ ~0.07–0.11 s kv（chunk 16384 的 KV pass 省）合計 ~1.0 s。
- **final**：old 82.7 avg / micro3 86.7 avg（+4.0 ms/step，+4.8%；8-step 都 +0.7 到 +7.4 ms；唔係大項但係一致的 +3–5 ms → 可能係 chunk 16384 對 final layer 的 chunk 數/一致；p74 1-step final old 81.8 vs micro3 86.8 都是 +5 → 一致）。
- **embed**：old 176.6 / micro3 177.7（+1.1，噪音）；**upload**：兩者 38.4（identical，第 0 步 88、之後 31）。
- DiT load：8.86 vs 8.87（identical）；refiner 0.72 vs 0.73；**sampler 211.333 vs 203.378（−7.955 s，−3.76%）**。sampler 的 avg per-step = 211.333/8 = 26.417 s（old）、203.378/8 = 25.422 s（micro3）；與 forward+final+embed+upload 的 avg（26,069.7+82.7+176.6+38.4 = 26,367.4 ms）/（25,068.9+86.7+177.7+38.4 = 25,371.7 ms）差 ~49–51 ms/step（python/sampler 迴圈/sigmas/print 等 overhead）。
- **DiT stage wall**（total_before_vae_s）：old 221.002 s / micro3 213.048 s（−7.954 s）。

### 3.2 parity（8-step final latents vs old）

`p75_latent_cmp` = `p74_latent_cmp.py`（同一腳本 copy）：`/home/imbelliz/h3-intel/.venv-xpu/bin/python p74_latent_cmp.py runs/old_res8/out/final_latents.pt runs/micro3_res8/out/final_latents.pt` →
```
video_latent: relL2 0.0, cos 1.0, bit_identical true, max_abs_diff 0.0, finite true/true, rms 1.1462643724389354 (both)
audio_latent: relL2 0.0, cos 1.0, bit_identical true, max_abs_diff 0.0, finite true/true, rms 0.5106080033499543 (both)
```
- **`cmp` 兩個 final_latents.pt 檔案 byte-identical**（sha256 `a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0` 兩邊相同）；檔案大小 14,376,597 bytes。
- **結論：`P11_ATTN_MICRO=3`（micro=1+2）在 8-step full cell 下對 `P11_ATTN_MICRO=0` 係 bit-identical**（video+audio 完整 latents）。同 p74 的 1-step 結論（relL2 0 / bit-identical）一致；per-column independence（只計保留欄位、pure-copy scatter）同 chunk invariance（chunk 8192 vs 16384 bit-identical，Phase 11 已證）在 8-step 重複使用下成立。
- 未有比較 p11_1344x768_124f/res8 的 final_latents.pt（Phase-11，sha256 b6dc3a79…）：**唔同**（不是 bit-identical）——預期：p11 res8 係 phase-10 原版 old path 但**唔同 lib**（phase-10 原 lib 6a666eff…？Phase 52 p10 lib）以及時間點/SEED 相同但 Phase-11 的 code path 係同一 p10 版本（8d38ce55…）；p54 old_res8 已證 vs p52 warm01 bit-identical。p75 old (4bb0b243 + micro patch adapted, MICRO=0 舊路徑) 的 latent rms 1.1463/0.5106 同 p54 old_res8（rms video 1.1463、audio 0.5106）一樣；但和 p11 res8 唔同（p11 res8 是什麼 rms？見 samples/p11_.../res8，可能係 p11 早期版 p10 的不同 chunk/版本/seed 噪音？）。**不影響本階段 A/B**（old 同 micro3 係同一 lib、同一 session，bit-identical）。若需要 cross-session anchor，可另外做（未做）。
- 其他 parity gate：`latents_vs_old.txt` 已存在於 `runs/micro3_res8/`；p75 冇做 1-step 另外 smoke（p74 已做）；p74 的 `P10_DUMP_QKVROPE` Q-col bit-compare（Q/V 欄逐位同、K 欄 dead-byte 差）已在 p74 證。

### 3.3 VRAM / host / power / temp（sampler 2 s xpu-smi 取樣）

| 量 | old_res8（98 samples） | micro3_res8（95 samples） | 備註 |
|---|---|---|---|
| **VRAM peak（MiB）** | **24,318**（flat 23,608；sampling 期間 24,129–24,222；spike 24,315/24,318） | **26,022**（flat 25,626；spike 25,720/25,813/25,961/26,022） | **<28 GiB ✓**；差 +1,704 MiB（~1.66 GiB）；餘量 old 4,714 MiB / micro3 2,666 MiB（以 28 GiB = 28,672 MiB 計：old 4,354、micro3 2,650）；spike 是 per-step 級（micro3 第 16 個 sample = step 0 附近的 chunk 瞬時） |
| VRAM flat（load 完後） | 23,608 | 25,626 | p10 weights 18,470.8 + ws 2,808.2（old）/ 4,852.3（micro3，+2,044.1 = kvc+qc @ chunk 16384）|
| **host MemAvailable min（MiB）** | **27,421** | **27,319** | 全程 >27 GiB（總 31,852 MiB）；max 29,158 / 29,159；host RAM headroom 好 |
| **power peak（W）** | **401**（avg 350.6） | **403**（avg 352.5） | 冇 power limit 觸發 |
| **GPU core temp peak（°C）** | 69 | 70 | 8-step 比 p74 1-step（63–64）高（更長時間 full load，正常） |
| **GPU mem temp peak（°C）** | 76 | 76 | 同 p74 1-step 62→（現在 76）；未到 throttle（xpu-smi 冇 throttle flag；freq 1200 MHz 未跌） |
| util peak / avg | 100% / 95.9% | 100% / 95.5% | engine busy 級；sampling 時 util ~96% |
| p10_reset_s | 0.016 | 0.037 | 同 p74（0.022/0.036） |

- VRAM timeline（`mon.log`；t=0 開始）：old：228 →（load）→ 7,538 → 12,701 → 17,899 → 23,527 → 23,608（load 完）→ 24,129…（sampling）→ 最後 24,120；micro3：228 → 2,360 → 7,538 → 12,793 → 18,009 → **25,553 → 25,626**（load 完）→ 25,626 flat，間歇 25,720/25,813/25,961/26,022。**8-step 冇再增長**（無 leak：old ~24.1–24.3 s 全程；micro3 ~25.6–26.0）→ 冇逐步 leak（8 個 step 的 flat 一樣；spike 們是 transient）。
- **OOM 風險**：micro3 26,022 < 28 GiB（餘 ~2.0 GiB）；host avail min 27,319（headroom 好）。p10_mem ws 23,323 MiB 係帳面；實測 peak 26,022 → 差 2,699 MiB（allocator/其他），同 p74 1-step 一樣（25,812 vs 23,323 = 2,489；正常）。
- 收尾（11:38:19Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU idle 228 MiB、util 0、power 58 W、temp 44 °C、avail 29,115 MiB、uptime 6:44、`xpu-smi ps` No data、leftover p11_run python=0。

### 3.4 對照（Phase 52 / 54 / 74 / 11 / omni）

| 量 | p11 res8（Phase-11, phase10 原版 lib） | p54 old_res8（`P11_ATTN_BACKEND=old`，lib 9f7524fe…） | p74 old step1（adapted lib，MICRO=0） | p74 micro3 step1 | **p75 old_res8** | **p75 micro3_res8** | omni cold（progress bar） |
|---|---|---|---|---|---|---|---|
| per-step forward ms | 26,101.8（avg 8） | 26,124（avg 8） | 26,092.0 | 25,066.0 | **26,069.7**（avg 8） | **25,068.9**（avg 8） | 23.0–23.6 s/step（avg 23.045） |
| attn ms | 16,879.9 | 16,905 | 16,717.7 | 16,724.2 | 16,857.8 | 16,843.7 | — |
| kv ms | 3,508.9 | 3,506 | 3,619.0 | 3,491.4 | 3,512.6 | 3,440.6 | — |
| mlp ms | 3,421.8 | 3,420 | 3,434.4 | 3,430.7 | 3,412.6 | 3,415.0 | — |
| 8-step sampler s | 211.584 | 211.774 | — | — | 211.333 | 203.378 | 184.0（8-step progress） |
| DiT stage wall s | 223.43 | 222.536 | — | — | 221.002 | 213.048 | 267.57（whole cold cell, incl TE） |
| VRAM peak MiB | 24,491 | 24,316 | 23,795（1-step） | 25,812（1-step） | 24,318 | 26,022 | 28,805（whole omni 3-stack） |
| host avail min MiB | — | 28,109 | 27,559 | 27,155 | 27,421 | 27,319 | 14,767 |
| 對 omni（avg 23.045）| +13.3% | +13.4% | +13.2% | +8.8% | **+13.1%** | **+8.78%** | — |

- **vs p74 1-step**：8-step old avg 26,069.7 vs p74 old step1 26,092.0 → −22.3 ms（−0.09%，噪音）；8-step micro3 avg 25,068.9 vs p74 micro3 step1 25,066.0 → +2.9 ms（+0.01%，一致）；**−1,000.8 ms/step 同 p74 1-step −1,026 ms 同級**（差 σ 噪）。**8-step 的節省穩定、同 1-step 的結論吻合**。
- **vs p54 old_res8**：p54 old_res8 26,124 → p75 old 26,069.7（−54 ms，−0.21%，cross-session 噪音級；p54 lib 9f7524fe… 係含 flash patch 但 BACKEND=old 的 code；p75 lib = adapted micro，MICRO=0 走原 fn() 路徑——性能一樣）。**vs p11 res8** 26,101.8 → 26,069.7（−32 ms）。**注意 p54 old_res8 的 latents 係 "vs p52 warm01 bit-identical"；p75 old_res8 係同 p75 micro3_res8 bit-identical（同 session）；p75 old 對 p54/p11 的 cross-session 對比只做 timing、冇 latents 對比**。
- **vs omni**：old 26.070 vs omni 23.045 = **+13.1%**（Phase 52 的 11–15% 區間中段）；micro3 25.069 vs 23.045 = **+8.78%**（同 Phase 74 的 ~8.8% 一樣，「未關閉」）。**未達成 omni cold 23.0–23.6 s/step 的 parity**（仍然同 stack 唔同：omni 係 CUTE_BHLD_D128，omni cold cell 的 8-step progress 184.0 s 唔含 load/TE；我們 203.378 s 係 sampler 8-step）。
- **where the remaining gap is**：per-step 25,068.9 = attn 16,843.7 + kv 3,440.6 + mlp 3,415.0 + final 86.7 + embed 177.7 + upload 38.4 other = forward − attn − kv − mlp = 25,068.9 − (16,843.7+3,440.6+3,415.0) = 1,369.6 ms；其餘 final 86.7 + embed 177.7 + upload 38.4，加 Python 週邊 ~51 ms/step（sampler avg 25,422 ms/step）→ 合計 25,068.9+86.7+177.7+38.4+51 ≈ 25,422 ✓。剩餘 ~2.0 s/step（8.8%）：(a) closed sidecar internal（~0.3–0.5 s；唔改 kernel 唔可動）、(b) fused KV/MLP on p10（kv 3.44 s、mlp 3.42 s；p73 miniharness 的 WG-parallel KV 6.7 ms/MLP 2.5 ms 級），(c) R=8192 vs 16384 chunk 對 WS/流水線（micro2 單獨只 −95 ms；chunk 16384 + column skip −1,000），(d) q-pass other ~1.07 s/step（qkv GEMM 之外的 q-pass out-proj/rope/gather/embed 等）。

### 3.5 事故 / 停止情況

- **0 事故**：2 次 gated 8-step runs 都 rc=0、GATE PASS（`old_res8` wall 221.98 s；`micro3_res8` wall 213.99 s）；每次 `timeout -k 45 --signal=INT 900`（實際 < 25% timeout）；單 process / 單 queue / 單 handle；單一 xpu-smi sampler（2 s，98/95 samples）；before/after gate snapshot；**冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie**；**冇 retry**；**冇第三個 GPU process**；冇其它 GPU job（`xpu-smi ps` No data；owner containers healthy 3 全程）。
- preflight baseline（11:27:56Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、avail 29,150 MiB、GPU idle 228 MiB / util 0 / power 58 W / temp 42 °C、uptime 6:33、load 0.14；`/tmp/xuan-xpu-p75` 同 `/tmp/xuan-xpu-p74` 都存在。
- `old_res8` after snapshot（11:32:15Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、avail 29,122；GPU 已回 idle 228 MiB / util 0 / power 101→58 W（after snapshot 即刻 102 W/60 °C，之後 11:32:35Z snapshot 62 W/49 °C → 冷卻中）→ 正常。
- `micro3_res8` after snapshot（11:36:43Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、avail 29,051；GPU idle 228 MiB / util 0 / power 102→58 W、core 60→44 °C。
- 收尾（11:38:19Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU 228 MiB idle / util 0 / 58 W / 44 °C、avail 29,115 MiB、uptime 6:44（連續、冇 reboot）、leftover python=0、/tmp/xuan-xpu-p75 & p74 exist。
- 冇 sysfs reset / reboot / poweroff / kill owner；冇兩個 GPU process 同時；冇改 owner 模型/venv/容器/系統；冇改 bot-2/NIMNIM 原檔；**冇 commit**。

---

## 4. 解釋與限制

1. **p75 係 p74 的 copy，冇改 source、冇重 build**：libp10dit.so md5 150c75a4… 係 Phase-74 adapted micro patch build 的同一 binary（cp -a）；`P11_ATTN_MICRO=0` 走原 validated old fn() 路徑（byte-for-byte 原 code）；`P11_ATTN_MICRO=3` = micro bit1（qkv-GEMM column skip + 2 pure-copy scatter kernels）+ bit2（default chunk 16384）+ chunk arg 0。**要確認的**：p74 的 build 檔仍然在 p74 tree（md5 對過）；p75 冇自己 rebuild → 若未來改 source 需要重 build，checklist 在 p74 §2.3。
2. **8-step 的 bit-identical**：video 與 audio 完整 latents 都 bit_identical true + `final_latents.pt` byte-identical（sha256 相同）——比 p74 1-step 的「vs old anchor 相同」更強（檔案級相同）。注意：p74 的 anchor 是 1-step、p75 的 anchor 是 8-step old；二者 rms 唔同（8-step 最後 sigma 0 的 denoise），**唔係同一個 anchor**；p75 的 A/B 在同一 cell、同一 session，bit-identical 成立。
3. **VRAM 解讀**：p75 的 2 s xpu-smi sampler 係外部取樣（sampling 每 2 s）；micro3 的 26,022 MiB peak 係實測，flat 25,626；p10 帳面 23,323.1；峰值與 p74 1-step micro3 25,812（same order，+210 MiB）。**注意 VRAM 餘量喺 micro3 剩 ~2.0–2.6 GiB（28 GiB cap）**；若之後加 fused KV/MLP workspace 或其他 buffer，需再量（Phase 54 也有 24,713 的 new backend peak）；**R=8192 的 chunk 選項（chunk=8192）在 micro3 下無效（bit2 唔開時 chunk 8192；micro=3 + chunk=8192 顯式 = bit1 only，唔同組合）；本階段只做 MICRO=0 chunk 8192 vs MICRO=3 chunk 16384（= p74 的 micro3 定義）**。
4. **VAE stage 唔在 p75 做（重要範圍限制）**：任務要求「完整 cell：DiT stage（p10）+ VAE stage（video decode/audio/mux；/tmp p74 tree 是否有 VAE libs/scripts？如缺，...列出實際完整範圍）」。**實際範圍 = DiT stage only（--stage dit）**：p75 tree / p74 tree 冇 VAE libs/scripts（p11 `--stage vae` 的文件路徑係 owner 模型 `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/` 的 video/audio VAE safetensors + owner venv vendor ComfyUI，唯讀；p11_run.py 的 `run_vae_stage` 可以用 `--stage vae --latents-pt <...>` 跑，但 p75 冇跑）。**參考（同一部 B70，Phase 11）**：`--stage vae` 的 video decode 55.37 s、audio decode 1.78 s、mux 1.81 s、vae stage total 67.96 s（VRAM peak ~6.3 GiB；`samples/p11_1344x768_124f/res8/timings_vae.json`）。**未做**：p75 的 final_latents.pt 解碼後 video frames/audio wav 同 p11 res8 的比較（因為 latents 唔同 anchor；如做需要先驗證 p11 res8 與 p75 old_res8 是否應同；可能係 phase-10 lib 版本/seed 初始化/時間差等；見 §3.2 註）。**若需要 end-to-end（TE→mp4）**，應在 Phase 76 用 `--stage vae`（separate process，~68 s，VRAM 6.3 GiB；唔同 DiT 同時）在 p75 的 latents 上跑，並 check frames/audio parity vs p11 或 vs old。
5. **8-step 的 noise 水平**：old 8-step range 92 ms（±0.18%）、micro3 63 ms（±0.13%）；p74 1-step cross-run noise ±0.5%；p75 old vs p74 old step1 −22 ms 係完全噪音內；**−3.84% 遠大於噪音** → 結論穩健。kv 的 −72 ms（−2.05%）同 1-step −108 ms（−3.0%）方向一致，但 8-step 平均較小（step 0 特別大 −113.7 被 8 平均拉平）；attn 的 −14 ms 係噪音；mlp +2.4 係噪音；final +4.0 ms（+4.8%）係一致的（每 step 都 +0.7 到 +7.4），值得 Phase 76 留意（可能係 chunk 16384 對 final-layer chunk buffer 的影響），但 4 ms 唔影響結論。
6. **「other」係 qkv-GEMM 的時間**：p10 的 ms[] 只計 blocks（ms[0] forward 總數）中的 attn/kv/mlp（ms[2..4]）同 final（ms[1]）；qkv 的 qkv GEMM、rope/gather、prologue 等在 ms[0] 但唔在 ms[2..4]（other = forward − attn − kv − mlp）；micro 的 qkv-GEMM column skip 省 ~0.9 s/step 喺 other，同 p74 的模型化一致。
7. **`P11_ATTN_MICRO` 係 process-global env，每次 call 讀**；`g_micro_ok` static（單 handle/process 規則下安全）；alloc fail-closed（kvc/qc alloc 失敗 → 全部 process 走 full GEMM）；**default `P11_ATTN_MICRO=0`（未改）**。
8. **cross-session parity 未做**：p75 old vs p54 old_res8（lib 9f7524fe…, BACKEND=old）的 latents 未直接比對（只有 timing 對照；p54 已對 p52 warm01 bit-identical）；p75 old vs p11 res8（lib 6a666eff…）的 rms 唔同（1.1463/0.5106 vs p11 res8 的 video_rms 1.1530 / audio_rms 0.5092，見 samples/p11_1344x768_124f/stats_summary.json res8.latent；同 p75 的 1.1463/0.5106 接近但唔同；**未直接比對 p11 res8 的 final_latents.pt 檔**（唔同 lib 版本／Time 點；只係 rms 級對照））。原因可能有：phase-10 lib 版本差異、p11 的 seed/初始化、或 p11 res8 的 chunk；**未靜態分析**（時間/優先級）。本階段的主要 gate（old vs micro3 同 session bit-identical）成立。
9. **未做**：VAE stage（見 4）；p11/p54 cross-session parity（見 8）；P10_DUMP_QKVROPE 在 8-step 下（p74 1-step 已做）；fused KV/MLP on p10；R=8192；p50c/d/e；av-vd/vae；B18/B19；phase51 patch；omni 對照 run（本階段唔需要）；TE 重跑（用 TE 快取）。
10. **未改**：worktree 以外；bot-2 / NIMNIM 原檔未改（唯讀）；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；**未 commit**；B70 保持開機。

---

## 5. 下一步（Phase 76 候選）

1. **是否將 `P11_ATTN_MICRO=3` 改 default？** 本階段證：8-step full cell 下 **bit-identical（檔-level）**、−1,000.8 ms/step（−3.84%）、VRAM 26,022 < 28 GiB（餘 ~2.0 GiB）、host avail >27 GiB、0 事故。**建議：仍保留 default `P11_ATTN_MICRO=0`**，把「改 default（env default / p10 內部 default flag）」交 coordinator/owner 決定：需要 (a) 確認 owner 可接受 VRAM 餘量 ~2 GiB（26,022 峰值）；(b) 若開 default，考慮 micro=3 的 alloc fail-closed 已有、但 `g_micro_ok` static 係單 handle 規則；(c) 需再跑一次 8-step 確認 repeatability（本階段兩個 run 各一次，雖然 8-step noise 很低）。
2. **fused KV/MLP on p10**：p73 的 P71 WG-parallel（KV 6.7 ms / MLP 2.5 ms warm 的 miniharness）接上 p10 的 chunk loop → 對 kv 3.44 s / mlp 3.42 s 的 stage 成本做 A/B（vs dense/omni）；注意 VRAM（fused workspace）在 26,022 峰值基礎上只剩 ~2 GiB。
3. **R=8192 end-to-end**：p10 chunk 8192 vs 16384 的 WS/流水、micro=1 vs 3 組合（micro=3 + chunk 8192 顯式 = bit1 only；micro=0 + chunk 16384 已 p74 micro2 做過 1-step 只 −95 ms）；8-step 下 chunk 16384 的 VRAM（本階段 26,022 vs old 24,318，+1.7 GiB）已知。
4. **closed sidecar residual**：~0.3–0.5 s/step 喺 sidecar 內部（唔改 kernel 唔可動）；可考慮 (c) vscale out fold（~0.085 s，唔 warranted）、sidecar q_len 偏好、vendor 側改動。
5. **p50c/d/e、av-vd/vae、B18/B19、phase51 patch** 等 backlog。
6. **VAE stage**（若需要 end-to-end）：`--stage vae --latents-pt runs/<tag>/out/final_latents.pt`（separate process，~68 s，VRAM 6.3 GiB；唔同 DiT 同時）；並比較 frames/audio（video decode 55.4 s / audio 1.8 s / mux 1.8 s）。
7. **cross-session anchor**：若要 cross-session 對照，用 p11/p54 的 latents 或 p75 的 old_res8 做 anchor（同一 session 內兩 run 已經 bit-identical）；p75 old_res8 的 latents 可以存起做 anchor（`samples/p75_fullcell/runs/old_res8/out/final_latents.pt` 14 MB；目前 workspace 只存 timings、latents 留喺 B70）。
8. **repeatability**：日後改 default 前再做一次 8-step（或 8-step ×2）確認。

---

## 6. 交付物

- `XPU_PORT_PHASE75.md`（本檔）。
- `xpu/phase75/patches/`：`README.md`（說明冇 source patch；p75 tree = p74 copy）、`p75_run_cell.sh.diff`（p74→p75 runner 小改：R=/tmp/xuan-xpu-p75、default steps 8、`--name xuan_p75_<tag>`）、`p75_env_snapshot.sh`（read-only pre/post snapshot helper；已修 outdir）、`p75_mon_summ.py`（mon.log → peaks）。
- `samples/p75_fullcell/`：`p75_summary.json`（機器可讀）、`p75_run_cell.sh`、`p75_env_snapshot.sh`、`p75_mon_summ.py`、`logs/{baseline_pre_1.out, after_old_res8.out, final_closing.out, build_p10.log, build_p6.log}`、`runs/old_res8/{run.log, gate.log, env_snapshot.txt, rc.txt, wall.txt, mon.log, mon_summary.json, host_mem.log, out/timings_dit.json}`、`runs/micro3_res8/{同上, latents_vs_old.txt}`。**final_latents.pt 唔在工作樹**（14 MB ×2；留喺 B70 `/tmp/xuan-xpu-p75/runs/*/out/final_latents.pt`，兩者 byte-identical sha256 a211c114…；需要可以 retar）。
- B70 `/tmp/xuan-xpu-p75` **保留**（45 MB：build、site、src、work、te_124f、runs/{old_res8,micro3_res8}、logs/、p75_*.sh/py、p74_* 舊 helpers）；`/tmp/xuan-xpu-p74` 未改、保留（72 MB，含 4 個 step1 run）；worktree 只有新檔（`XPU_PORT_PHASE75.md`、`xpu/phase75/`、`samples/p75_fullcell/`），**未 commit**；bot-2 / NIMNIM 原檔未改；owner venv/模型/容器/系統未改。

**參考命令（重現）**
```bash
# tree（已在 B70 建好；重現：）
ssh b70 'cp -a /tmp/xuan-xpu-p74 /tmp/xuan-xpu-p75 && rm -rf /tmp/xuan-xpu-p75/runs/*'
# gated 8-step runs（先 old 後 micro=3；timeout 900 s INT + 45 s grace）
ssh b70 'cd /tmp/xuan-xpu-p75 && P11_ATTN_MICRO=0 bash ./p75_run_cell.sh old_res8 900 8 res_multistep 8192'
ssh b70 'cd /tmp/xuan-xpu-p75 && P11_ATTN_MICRO=3 bash ./p75_run_cell.sh micro3_res8 900 8 res_multistep 0'
# parity（B70）
ssh b70 'cd /tmp/xuan-xpu-p75 && /home/imbelliz/h3-intel/.venv-xpu/bin/python p74_latent_cmp.py \
  runs/old_res8/out/final_latents.pt runs/micro3_res8/out/final_latents.pt'
# snapshots / monitor summary
ssh b70 'cd /tmp/xuan-xpu-p75 && bash p75_env_snapshot.sh <label> logs'
ssh b70 'python3 /tmp/xuan-xpu-p75/p75_mon_summ.py runs/<tag>/mon.log runs/<tag>/host_mem.log runs/<tag>/mon_summary.json'
```

**B70 主機狀態（收尾，2026-12-25 11:38:19Z；另 11:52:10Z 再 check 仍綠）**：uptime 6:44→6:58（同 12:54 +08 開機，連續、冇 reboot）；GPU idle 228 MiB（11:52:10Z 一次瞬時量到 415 MiB，之後再量回 228）、util 0%、power 58 W、temp 44 °C（core）/42–46 °C（mem）；resets 0、oops 0、oom 0、zombies 0、owner healthy 3；host avail 29,115→29,162 MiB（/31,852）；`xpu-smi ps` No data、leftover p11_run python=0；`/tmp/xuan-xpu-p75`、`/tmp/xuan-xpu-p74` 保留；工作樹未 commit。
