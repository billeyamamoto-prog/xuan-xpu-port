# Phase 49 T2VA layer-0 prologue divergence — static root-cause report (NIMNIM, 2026-12-24)

Scope: static comparison of the Phase 49 tree (`ref-p49-debug/work/`, = B70 `/tmp/xuan-xpu-p49`
for the files Phase 49 did not change) against the tela_rocm oracle (`tela_rocm_ref/dit.py`,
`weights.py`), the gold script (`tokenizer_gold/tools/p49_t2va_gold.py`), the owner gold dumps
(`results_owner_gold/`, `results/p49_layer_diag.json`, `results/p49_parity_summary.json`) and the
validated DiT library (`xpu/phase13/p13b_dit.cpp`, `xpu/phase6/p6_dit.cpp`, `xpu/src/p5_dit_run.cpp`,
`xpu/src/adaln_xpu.cpp`). No compiler, no GPU — everything below is line-traced. Public technical
information only.

**TL;DR — the divergence is NOT in the DiT prologue math.** The layer-0 prologue
(`rmsnorm_mod_bf16`), the AdaLN modulation path, RoPE, attention, final layer — all match
`dit.py` line-for-line, exactly as validated in Phases 13b/13c/13d. The relL2 1.08 at
"layer-0 prologue" is produced **before the DiT library is reached**: the C++ pipeline adapter
(`xpu-pipeline/src/dit_adapter.cpp`, `P6DiTBackend::forward`) hands the validated p6/p13b ABI
**float arrays where the ABI moves raw bf16 bit buffers**. The packed conditioning sequence that
reaches the DiT on the B70 is byte-scrambled. This is finding **F1 (CRITICAL) of the Phase 47
static review** (`p47-review-out/PHASE47_REVIEW.md`), whose fix patch was **never applied** to the
Phase 48/49 trees — the Phase 49 dump comparison is the first measurement that could see it,
because it is the first gold reference that exercises the C++ adapter's device path.

---

## 1. The first divergence (Task 1)

### 1.1 The p6/p13b ABI (ground truth, `p6_dit.cpp` / `p13b_dit.cpp`)

| call | buffer | bytes moved | element type |
|---|---|---|---|
| `p6_embed_batch` kind 0/1 **input** `rows` | `din` | `n*in*4` (`in`=96/32) | **f32** (p6_dit.cpp:591-592) |
| `p6_embed_batch` kind 2 **input** `rows` | `din` | `n*5120*2` | **bf16 bits** (p6_dit.cpp:605-606) |
| `p6_embed_batch` **output** `out_bf16` | `dout` | `n*5376*2` | **bf16 bits** (p6_dit.cpp:600, 628) |
| `p6_upload` **input** `x_bf16` | `w.x` | `S*5376*2` | **bf16 bits** (p6_dit.cpp:553) |

The Phase 13b/13c/13d validation ("packed x bit-exact vs gold packed_h", "prologue vs gold
attn_in 1.80e-5", "adaln tables rel 2.2e-3", "t_emb max abs 0.0") was done through the **Python
orchestrator** (`xpu/phase13/p13_run_helpers.py`, `p13b_step0_test.py`), which passes torch
**bf16 tensors** into these exact ABI points (`sda.embed(2, cond_bf16, ...)`,
`sda.upload(x_bf16, ...)`). The validated numbers never exercised the C++ adapter.

### 1.2 The adapter's wrong assumption (`dit_adapter.cpp`, phase 48/49 tree)

`P6DiTBackend::forward` builds everything as **f32 host vectors of "bf16-valued f32"**:

- `text_rows` — `std::vector<float>` (dit_adapter.cpp:~1636-1648), passed to
  `rt->embed_batch(uh, 2, text_rows.data(), ...)`;
- embed outputs `vout / cout(cond video) / aout / cout(cond audio) / tout` — all
  `std::vector<float>` (dit_adapter.cpp:~1712-1806), while p6 d2h's only `n*5376*2` bf16 bytes
  into their first half;
- the packed `x` — `std::vector<float>` at **f32 row offsets**, then
  `rt->upload(uh, x.data(), ...)` while p6_upload h2d's `S*5376*2` bytes.

The host tests never caught it because the fake runtime in
`xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp` (`fake_upload` reads `x_bf16` as
`const float*`, `fake_embed_batch` writes f32 marker floats) implements the **same wrong f32
convention** — 416/416 + 39/39 assertions ran against a fake that shares the adapter's bug.

### 1.3 Byte-exact trace for the Phase 49 sample (S=37: text 7 | audio 10 | video 20)

Working in units of one bf16 row (5376 bf16 = 5376*2 bytes; the f32 x buffer holds 2 such units
per float-row). Each embed block is memcpy'd into x at byte offset `2F` (f32) but read by
p6_upload at byte offset `F` (bf16), and each block is half-filled with the bf16 bits followed by
zero padding (the float vector's second half):

| device x rows (what the DiT actually sees) | content | should be |
|---|---|---|
| 0–6 | text embed bits (garbage — see 1.4) | text rows 0–6 |
| 7–13 | **all-zero rows** | audio rows 0–6 |
| 14–23 | **audio embed bits** (correct values, wrong place, +7 rows) | audio rows 7–16 |
| 24–33 | **all-zero rows** | video rows 0–16 |
| 34–36 | video embed bits 0–2 (correct values, wrong place) | video rows 17–36 |
| (rows 37+ …) | video embeds 3–19 + padding **lost beyond the `S*5376*2` read window** | video rows 17–36 |

### 1.4 Why the measured numbers match this exactly (`p49_layer_diag.json`)

- **text relL2 1.36 / cos 0.21**: kind-2 input bug — p6 reads `n*5120*2` bytes from the f32
  `text_rows` buffer; every bf16 element = bytes [4j:4j+2] of float j = the low 16 bits, which
  `bf16_rne_round` zeroed → the condition_proj sees `[0, v0, 0, v1, …]` (half zeros, values at
  2× position, TE columns 2560–5119 dropped). Garbage conditioning, exactly the Phase 47 review's
  F1 prediction.
- **audio relL2 0.86 / cos 0.52**: rows 14–16 of ours are **exactly** gold's audio rows 7–9
  (correct audio embed bits, and their mod_row is still 2 = the audio tag of segment [7,17)) —
  a shifted partial match inside a 10-row region ≈ 3 correct rows → cos ≈ 0.5. ✓
- **video relL2 0.92 / cos 0.47**: rows 34–36 of ours are **exactly** gold's video rows 17–19
  (mod_row 0 = the video tag). 3 correct rows of 20 → cos ≈ 0.47. ✓
- Prologue relL2 1.08 / cos 0.35 = the mixture; after_blk0 1.17 then chaos amplification
  (gold's own layer gain) → E2E video 1.08 / audio 1.00 / latent 1.09. Everything finite and
  plausible-looking — silent wrong-data, as predicted.
- Also consistent: **Phase 13's Ref2VA numbers were 1e-2..1e-3** because that chain fed
  `p6_upload` from the Python orchestrator (correct ABI); only the CLI path (C++ adapter) has the
  bug, and Phase 49 is the first time the CLI path met a gold reference.

### 1.5 The minimal fix (patch `p49a_dit_adapter_bf16_abi.patch`)

Adapter-only, mechanical; validated p6/p13b/p5/adaln files untouched:

1. `text_rows` → `std::vector<uint16_t>` of RNE bf16 **bits** (new helper `bf16_rne_bits`).
2. embed outputs `vout/cout/aout/tout` → `std::vector<uint16_t>`; packed `x` →
   `std::vector<uint16_t>` at bf16 row offsets; `upload` receives the bf16 byte stream.
3. kind 0/1 embed **inputs stay f32** (`video_bf16val`, `audio_patch`, cond patches — already
   correct: real p6 reads `n*in*4` into `float* din`; keep the `bf16_rne_round` widen-back, now
   with a corrected comment).
4. `p49a_test_fake_runtime.patch`: the fake runtime updated to the real ABI (reads/writes bf16
   bits; recorded vectors widened to f32). No assertion read the affected buffers (`last_x` /
   `last_embed_rows` are recorded but never checked), so ctest 23/23 + 24/24 + 416/416 + 39/39 +
   78/78 + 117/117 should hold.

Expected effect: prologue vs gold attn_in drops from 1.08 to the bf16/refiner floor —
text ≲ 8e-3 (the token_refiner's known 0.6–0.8% non-bit-exact bf16 accumulation floor, Phase 13),
audio/video ≲ 2e-3 (Phase 13c measured 1.8e-5 with torch-built inputs). E2E should land in the
Phase 13 band (step-0 velocity ~2.5e-2..1e-1 depending on chaos gain at this small shape).

### 1.6 Checked-clean list (Task 1, in the requested order)

| item | verdict |
|---|---|
| text_embed / negative-branch handling | CLEAN — TE hidden cols [0,5120) taken, pad cols dropped; neg branch = same path with `neg_text_embed`/`neg_text_len`; CFG blend `v_pos + cfg*(v_pos-v_neg)` in `forward_step_cfg_audio` (linear ⇒ equivalent to vendor per-branch under the p49b recombination). The neg branch inherits the same p49a fix. |
| packed layout (video/audio pack, offsets) | CLEAN — implicit T2VA [text\|audio\|video]; with segments [text\|cond\|audio\|video]; audio `pack_audio` channel-major (ch outer, t inner) == dit.py `permute(1,2,0)`; video patchify row order (t, h/2, w/2), col (c, ph, pw) == dit.py `einsum("nctrhpwq->nthwcrpq")`; tail audio rows = `(hidden_numel - video_numel)/32` with `2*T_a` stereo rows. **Except** the byte-offset corruption of §1.3 (p49a fixes it). |
| patchify/unpatchify geometry | CLEAN — patchify == reference; unpatchify writes `[c][t][2i+di][2j+dj]` from row-major (t,i,j)+(c,di,dj) == `unpatchify_video`; sign `-out_v` = ComfyUI wrapper negation, pipeline euler `x += (σ_next-σ)·v` == vendor (dt=-1 at 1→0). |
| timestep/sigma embedding | CLEAN for this sample — `t_v = 1-max(σ,1e-6)`, `t_a = 1-time_shift(σ_v,12,3)` (via `sigmas_a`), σ=1 ⇒ t_v=t_a=0 both sides; `adaln_curve_lookup` lerp table[i0..i0+1]·frac == dit.py `_time_embedding` (Phase 13b: max abs 0.0 vs gold); unique_t = sorted{0, 0.999, 1} ⇒ M=3 both sides; mod_row = t_row*3 + tag (text 1, video 0, audio 2) == gold `mod_segments`. |
| AdaLN modulation (the Phase 13 suspect) | CLEAN — `adaln_linear_f16` f32 t_emb × bf16-rounded f16 weights (Phase 13c: rel 1.9e-8), **no silu in curve form** ✓; `adaln_split6` reads raw at flat offset `r*32256 + c*H` with r = t_row*3+tag — **exactly** dit.py's `view(M*3, 6H)` reshape; chunk order shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp ✓; `rmsnorm_mod_bf16` = bf16(h·(1+s))+sh with single roundings == `_mod_scale_shift` on bf16. |
| RMSNorm epsilon | CLEAN — 1e-5 in `rmsnorm_mod_bf16`, `launch_rmsnorm_bf16`, qk-norm == `EPS=1e-5` in dit.py. |
| RoPE / mrope positions | CLEAN (DiT) — text pos [i,0,0]; audio grid (cursor+t, 0, w_low/w_high) channel-major halves; video t-grid = cursor + cumsum(5/3·FRAME_PER_TOKEN[k%5]); frame axes `(k·(ratio/n)+(1-ratio)/2)·32` with ratio=1, n=2 ⇒ [0,16]; cos/sin [S,48] axis-major 16 freqs == `rope_angles` cat(t,h,w); split-half rotation pairs (j, j+48) == `rotate_half_split`. The **TE mrope** (three identical rows 0..S-1) is a separate, already-validated path (Phase 49: TE parity 1.1e-3 = bf16 floor; zero-pos control 3.5e-3). |
| attention QKV layout / head split | CLEAN — qkv [S,21504] split 3×7168, per-head 128, q/k/v thirds; qk-norm+split-half RoPE on first 96 dims (bf16 cos/sin, the Phase 13d arithmetic); dense attention scale 1/√128; SDPA semantics == vendor. |
| residual gate | CLEAN — `gated_residual_p5`: `x += delta·gate[mod_row]` == `_mod_gate`. |
| MLP / SwiGLU | CLEAN — fc1 [S,28672], gate = first half, up = second == `chunk(2)`; bf16 swiglu; (p13b path uses bf16 GEMMs + dequant-unrotated weights — the Phase 13b-validated gold operator). |
| velocity / audio output pointer wiring | CLEAN — video unpatchify to [24,T,h,w] flat == reference; audio rows [2T,32] → `[c][ch][t]` via `aov[(c*2+ch)*T+t] = -oa[(ch*T+t)*32+c]` == `unpack_audio` inverse; final-layer mod rows = t_row (tag≠1), shift=cols[0,H), scale=cols[H,2H) == `_final_mod`. **Except** the missing audio_scale recombination (§2). |

---

## 2. Audio tail / velocity geometry (Task 2)

- **Pack/unpack and row geometry: CLEAN** (see table). The low audio correlation is **not** a
  packing bug.
- **Second bug (real): the vendor `audio_scale` recombination is missing.** The vendor model
  wrapper (dit.py:424-516, and the owner ComfyUI path the gold ran) does, per step, with
  `scale = model.audio_scale()` (= 4.0, confirmed in `gold_meta.json`):
  - feeds the DiT `audio_x = audio_src · carry`, `carry = time_shift(σ_v,12,3)/σ_v`
    (carry = 1 only at σ=1);
  - returns the audio velocity
    `v_a = (1−scale)·(audio_src·carry) + (1+(scale−1)·σ_a)·(−raw_a)`.
  The CLI audio-steps with `−raw_a` only. At the gold sample (σ=1, carry=1) that is
  `x_a − (−raw_a)` vs vendor `x_a − (−3·audio_src + 4·(−raw_a))` → the final audio latent and
  PCM can never match (audio relL2 1.0 / latent 1.83 / velocity 2.58) even after p49a.
  **Patch `p49b_audio_scale_carry_OPTIONAL.patch`** (separable, `xpu-pipeline/src/xpu_pipeline.cpp`
  Stage B1 only): hoists `audio_on`, scales the hidden buffer's audio tail by `carry` around the
  DiT call (backup/restore — the sampler state is untouched; no-op at carry=1), then applies
  `v_a = (1−scale)·audio_src·carry + (1+(scale−1)·σ_a)·v_a` after the call. Linear in `v_a`, so
  it is equivalent to the vendor's per-branch recombination under CFG blending. `lock_audio`
  semantics untouched (euler_step already skips the audio update). `kH3ModelAudioScale = 4.0f`
  is the vendor constant for this checkpoint family; set 1.0f to disable.

---

## 3. Deliverables

Folder `p49-prologue-out/` (this folder):

| file | content |
|---|---|
| `p49a_dit_adapter_bf16_abi.patch` | **REQUIRED.** Root-cause fix. Base: `/tmp/xuan-xpu-p49` (= p48 tree + p49 patch; `xpu-pipeline/src/dit_adapter.cpp` is byte-identical to `xpu/phase48/work/…` — Phase 49 did not touch it). |
| `p49a_test_fake_runtime.patch` | **REQUIRED companion.** Fake runtime to the real ABI (base: `xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp` = phase48 work file). |
| `p49b_audio_scale_carry_OPTIONAL.patch` | Secondary fix for the audio stream (base: `xpu/phase49/work/xpu_pipeline.cpp`). Apply after p49a is verified; separable. |

- Apply from the tree root with `patch -p1` or `git apply -p1`. All three verified with
  `git apply --check -p1` against the exact base files.
- **Do not also apply `p47_review_fixes.patch`'s F1 hunks** — p49a is the same fix rebased onto
  the p48+p49 file (p48 changed the segment/cond handling around it). The other p47-review
  findings (F2 std::free-on-USM, F3, …) are independent and out of scope here.
- Kept intact: tokenizer/TE (p49 files untouched), VAE/CFG/ABI seams, `dit_adapter.hpp`
  declaration, p6/p13b/p5/adaln validated math, fallbacks/safety constraints (fail-closed
  validation, stage manager, release ordering, chunk caps), no CLI flag changes.

## 4. What B70 should re-run first

1. **Host suites** after applying p49a + test patch: ctest 23/23, real-modules 24/24,
   `xpu_p43_dit_adapter_test` (expect 416/416 — fake convention changed, no assertion reads the
   affected buffers), `xpu_p43_real_adapters_test` 39/39, CLI runner 78/78, pipeline stages 117/117.
2. **Layer-0 prologue vs gold** (the decisive check): SYCL rebuild, CLI T2VA seed42 with
   `P13B_DUMP_DIR=/tmp/p49tmp/xpdump2 P13B_DUMP_STAGES=0`, compare `xp13b_s0_prologue` vs the
   existing gold `attn_in` per region (same script as `p49_layer_diag.json`). Expected: text
   ≲ 8e-3 (refiner bf16 floor), audio/video ≲ 2e-3, overall ≲ 5e-3 — vs 1.08 before.
   If the prologue is clean but after_blk0 is not, isolate with `P13B_LAYER_ONLY=0` feeding
   gold `packed_h` (the Phase 50 plan's iso probe).
3. **Owner gold E2E** (`p49_t2va_gold.py --no-decode` + decode, same CLI shape/seed):
   expect video relL2 to leave the 1.08 regime and land in the Phase 13 band (≤ ~1e-1,
   chaos-dependent at this shape); final-latent cos should rise from 0.23.
4. Then apply **p49b** and re-run the same E2E: **audio** relL2/latent/velocity are the numbers
   that move (expect audio latent 1.83 → small; audio–velocity correlation up). Re-run
   `p49_parity_summary.json` for the record.
5. Only then consider larger shapes / multi-step (the `temporal_shape` convention gap and the
   DiT plan-S upper bound remain the known Phase 50 items, unchanged by this fix).

## 5. Secondary findings (ranked)

1. **(fixed by p49b)** Missing vendor `audio_scale` recombination + audio input carry (§2) —
   blocks audio parity independently of the prologue; at multi-step σ<1 the missing input carry
   additionally perturbs the audio conditioning rows.
2. **(process)** The fake runtime encoded the adapter's assumption instead of the real ABI —
   p49a's test patch aligns it; worth a rule: any vtable fake must be derived from the extern "C"
   ABI, not from the caller's local convention.
3. **(cosmetic, no patch)** `bf16_rne_round`'s old comment claimed kind-2 semantics; corrected in
   p49a. `use_spark` still computed-but-unused; plan-S upper bound and `temporal_shape`
   convention remain the team's Phase 50 items 2/3.
4. **(info)** `p6_embed_batch` silently truncates when a caller passes a float buffer where bf16
   bits are expected (the h2d sizes are caller-determined). A size/stride assertion in the p6
   ABI (or documented byte contracts in `dit_adapter.hpp`) would have turned this class of bug
   into a loud failure. Not patched (validated file).
5. **(supplement, cross-checked — REJECTED as a p49 root cause; see §6)** 外鄉人's
   "L0 prologue modulation mismatch (gold-implied (1+scale)≈0.025 vs our mod6[1] mean
   −0.44…−0.90, 2.3×)" hypothesis: the modulation path is measured-correct against gold
   (Phase 13b direct table probe), the 2.3× number is the documented Phase 13 hook-collision
   artifact, and the Phase 49 dump itself proves the modulation stack bit-correct on the rows
   the byte-scramble leaves in place. The delivered `xpu-ref2va-precision` tarball contains no
   AdaLN design and none of its f32-out op variants can be folded into the gold-parity overlay
   (each diverges from the bf16 gold operator — verified op-by-op against dit.py, §6.3).

---

## 6. Supplement (msg_e83dc6000213): the modulation-mismatch hypothesis, cross-checked

### 6.1 Slicing order / pre-activation / weight layout at the modulation Linear — vs dit.py

Oracle (`tela_rocm_ref/dit.py:387-400`, `weights.py:297-298`, `dit.py:297-302`):

```python
ada = t_emb @ blk["adaln_w"].T + blk["adaln_b"]          # [M, 96768]; adaln_w f16→f32, bias bf16-rounded
ada = ada.view(t_emb.shape[0] * 3, 6 * DIT_HIDDEN)       # row-major: row r = t_row*3+tag, 32256 wide
shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada.chunk(6, dim=-1)
```
t_emb = `torch.lerp(table[i0], table[i0+1], frac)` on `adaln_t_table` — **no activation**
(curve form; `apply_silu = not use_adaln_curves`).

C++ (`adaln_xpu.cpp:38-55, 61-106, 112-126`, consumed in `p13b_dit.cpp:250-253, 257, 287, 290`):

| property | dit.py | C++ | verdict |
|---|---|---|---|
| t_emb table lookup | clamp(t,0,1)·1024, i0=floor clamp ≤1023, lerp | `adaln_curve_lookup` identical formula, no activation | IDENTICAL (Phase 13b probe: max abs 0.0 vs gold t_emb) |
| weight matrix / transposition | `ada = t_emb @ W.T + b`, W [96768,8] row = output | `out[m·96768+n] = Σ_k te[m,k]·W[n,k] + b[n]` | IDENTICAL layout (W row = output col n) |
| row index | `.view(M*3, 6H)`: row r at flat `r·32256` = `t_row·96768 + tag·32256` | `adaln_split6` reads raw at flat `r·6H + c·H`; mod_row = `t_row*3+tag` | IDENTICAL (Phase 13b: mod_segments identical item-for-item) |
| chunk order | chunk(6, dim=-1): shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp | mod6[0..5] in the same order; usage `rmsnorm_mod(x, n1, mod6[0], mod6[1])`, `gated_residual(·, mod6[2])`, then mod6[3]/[4]/[5] | IDENTICAL |
| pre-mod activation | none (curve form) | none | IDENTICAL — **no silu anywhere before the mod Linear** |
| mod formula | `h·(1+s)+sh` in bf16 (three bf16 roundings) | `rmsnorm_mod_bf16`: bf16(1+sc), bf16(h·sc1), bf16(+sh) | IDENTICAL (Phase 13c: prologue vs gold attn_in 1.80e-5) |
| weight precision | dit.py keeps W **f16-exact** widened to f32 (`weights.py:297`) | C++ rounds W f16→f32→**bf16** | micro-difference ~1.6e-3 per weight value — and the C++ side is the faithful one: the **actual B70 gold** (owner ComfyUI, `p49_t2va_gold.py:108` loads the model `dtype=torch.bfloat16`) bf16-rounds these weights; Phase 13c probed the vendor operator at rel 1.9e-8. Bias is bf16-rounded on both sides (`weights.py:298`). tela_rocm's f16-exact choice is a reimplementation nuance, 3 orders of magnitude below 2.3×. |

**Answer to (1): no different slice order, no different pre-activation, no different
layout/transposition.** The C++ modulation path is structurally identical to the oracle, and
measured-correct against the B70 gold: Phase 13b (`p13b_adaln_probe.py`, XPU_PORT_PHASE13.md §1b)
dumped gold's six adaln_proj output tables and compared them to our mod6 → **rel 2.16e-3–2.45e-3
(the bf16 cast floor)**, t_emb identical, mod_segments identical. The "2.3× / implied
(1+scale)≈0.025" number traces to `p13_gold_dump.py` registering the same `attn_pre` hook on
`blk.attn` AND `blk.mlp`; the later-registered MLP hook overwrote `attn_in_blk0` with the **MLP
input** (rms 0.108); the true attention input (rms 0.2405) matches our mod6 reconstruction at
6.0–6.4e-3 (= torch RMSNorm bf16 rounding). 外鄉人's DESIGN.md §1 quotes the pre-retraction
Phase 13 item #1 text; the retraction is in the same phase report (§1b, §3.2).

### 6.2 Answer to (2): can it explain the Phase 49 relL2 1.08 and the low audio correlation? No.

1. **The Phase 49 dump itself proves the modulation stack bit-correct in the exact failing run.**
   The byte-scramble (§1.3) leaves device rows 14–16 (correct audio-embed bits, mod_row = 2) and
   rows 34–36 (correct video-embed bits, mod_row = 0) in place. For those rows our prologue output
   equals gold's attn_in (that is what produces the measured audio cos 0.52 / video cos 0.47
   partial matches at displaced positions). Row-exact equality there requires tvals → curve
   lookup → f16 GEMV → split6 → row index → (1+s)·h+sh all bit-correct for tag-2 and tag-0 rows
   **in the p49 CLI run on the B70** — a 2.3× modulation error would corrupt those rows too, and
   no region would show gold-exact rows.
2. **Structural argument.** Any modulation slicing/activation/scale fault applies a wrong but
   deterministic per-row affine map: the error appears in ALL rows of ALL regions, and a scale
   error preserves per-row direction (region cos stays ≈1 for pure-scale, degrading only via the
   shift term). The measured cos 0.21/0.52/0.47 with rows exactly matching at *shifted positions*
   is impossible under a modulation-only fault and is quantitatively predicted by the ABI
   byte-scramble.
3. **Audio.** The prologue-region audio mismatch is the displaced audio rows (byte-scramble);
   the audio latent/PCM gap that remains at σ=1 is the missing vendor `audio_scale` velocity
   recombination (`v_a = −3·audio_src + 4·(−raw_a)` vs the CLI's `−raw_a`) — the second fix,
   already delivered as `p49b_audio_scale_carry_OPTIONAL.patch`. The modulation hypothesis
   contributes nothing to either.

### 6.3 The `xpu-ref2va-precision` tarball — verified op-by-op against dit.py; nothing folded

The tarball (extracted read-only to `ref-p49-debug/xpu-ref2va-precision/`) contains **no AdaLN /
modulation design at all** (grep: no adaln/mod6/mod_row/t_emb/ada references in
`src/ref2va_precision.cpp` / `include/ref2va_precision.hpp`). It is an f32/compensated op-precision
module whose premise is the retracted Phase 13 item #1 plus the real per-layer op-noise item #2.
Judged as parity work, each design **diverges from the bf16 gold operator**, because the gold
model's ops ARE the bf16 roundings — matching gold means reproducing them, not removing them:

| their design | gold operator (dit.py / vendor) | verdict for the parity overlay |
|---|---|---|
| `rmsnorm_f32` (no bf16 cast) | `F.rms_norm(bf16)` → bf16 out; mod in bf16 (3 roundings) | REJECT — the bf16 boundary is part of matching gold (prologue 1.8e-5 measured WITH it); f32-out would move us away from gold |
| `qk_rmsnorm_rope_f32` | comfy_kitchen fused op with bf16 materializations (Phase 13d matched it to 7.2e-6) | REJECT for parity |
| `swiglu_f32` / `residual_add_f32` / `gated_residual_f32` | bf16 silu·up, bf16 residual adds | REJECT for parity |
| `gemm_f32_acc` (f32 out) | bf16 `F.linear` (f32 accum, single bf16 cast) — the p13b path already reproduces this | REJECT for parity (f32-out diverges) |
| `attention_pv_compensated` (Kahan) | torch SDPA | REJECT for parity (different operator; our attention already 5.9e-4–1.7e-3 isolated) |
| `condition_to_f32` (keep f32 until GEMM) | gold `packed_h` is bf16 (embeddings cast to bf16) | REJECT for parity |
| `bf16_rne` helper | RNE | fine (matches ours) |

**Disposition:** keep p49a/p49b as the overlay, unchanged. The module is not harmful as code —
as a *non-default precision experiment* it could later be measured against gold dumps (it targets
the per-layer op-noise floor, Phase 13 budget item #2), but it must never be wired into the
gold-parity path by default, and its stated item-#1 motivation should be corrected to cite the
Phase 13b retraction.
