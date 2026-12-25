# M1.4 (Roadmap) — the ACTUAL vendor ComfyUI VAE path: trace, 10.5 s gap attribution, ROII-ranked optimizations

Static analysis, no B70, no DPC++, nothing committed. Analyzes the path that ACTUALLY ran in
Phase 83 (`p11_run.py --stage vae` → vendored ComfyUI), NOT the C++ `vae_perf_opt`/`video_vae_gpu`
stack (that other stack is a different implementation with 5× different timing — Phase 29: 274.85 s
vs Phase 52/83: 55.4 s — and its `R9700_VAE_PROFILE` knob does not exist on this path).

Evidence classes used below (and kept honest throughout):
- **[MEASURED]** — read directly from the Phase 83 artifacts in `ref-m14/p83_vae_profile/`.
- **[INFERRED]** — arithmetic on measured numbers + public ComfyUI source structure.
- **[B70]** — only a measurement on the B70 can settle it (the exact measurement is named).

Sources: `ref-m14/XPU_PORT_PHASE83.md`, `ref-m14/p11_run.py` (md5 5e63083b…, byte-identical to the
p82/p83 tree), `ref-m14/p83_vae_profile/runs/p83_vae_default_124f/{timings_vae.json, mon.log,
host_mem.log, run.log, mon_summary.json, wall.txt}`, `ref-m14/p83_patches/*`, the other reviewer's
`ref-m14/M14-VAE-{DECODE,IMPLEMENTATION}-NOTES.md`, and PUBLIC ComfyUI master
(`comfy/sd.py`, `comfy/ldm/minimax/vae.py`) for implementation structure.

---

## 1. Task 1 — the actual path

### 1.1 What runs the 55.5 s decode — full trace

`p11_run.py run_vae_stage()` (lines 168–274; MEASURED source) per step, with the vendor structure
from public ComfyUI (`comfy/sd.py` `VAE.decode`, `comfy/ldm/minimax/vae.py` `MiniMaxH3VideoVAE`):

1. `torch.load(final_latents.pt, map_location="cpu", weights_only=False)` — 14.4 MB pickle; **untimed** by any per-stage timer, but INSIDE `total_s` (`t_total0` is set in `main()` before `run_vae_stage`) → part of the gap.
2. `sys.path.insert(VENDOR)`; `import comfy.sd, comfy.utils, comfy.model_management` — first comfy import chain; **untimed** (inside `total_s` gap).
3. `load_torch_file(VIDEO_VAE, safe_load=True)` + `comfy.sd.VAE(sd, device=mm.vae_device(), dtype=torch.bfloat16)` — **timed: `video_vae_load_s` 0.175 s** [MEASURED]. This is file read + module construction only; **weights move to the device later, inside decode()** (`VAE.decode` calls `model_management.load_models_gpu(...)` before sampling) — i.e. **weight staging is inside `video_vae_decode_s`, not in the load number** [INFERRED from public `VAE.decode` lines 1409–1424].
4. `vvae.decode(x_v.to(device, float32))` — **timed: `video_vae_decode_s` 55.526 s** [MEASURED]. Inside it (public structure):
   - `memory_used_decode` estimate → `load_models_gpu(patcher, force_full_load)` → `batch_number = free/mem_used` (≥1);
   - `comfy_has_chunked_io = True` → **pre-allocates the output buffer** `torch.empty((1,3,124,768,1344), f32)` ≈ 1.43 GiB, then `first_stage_model.decode(samples, output_buffer=…)`; latents are re-cast to `vae_dtype = bfloat16` (p11_run constructs the VAE with `dtype=torch.bfloat16` [MEASURED arg]);
   - `MiniMaxH3VideoVAE.decode` → `z*std+mean` (bf16) → **`decode_temporal`**: `_decode_temporal_chunks(37)` → `pad_tokens=0, num_chunks=7` → per chunk: `clip_z` = 5+2=7 latent frames (28 decoded frames incl. 8-frame temporal overlap), `_adaptive_decode` → **`tiled_decode`** with `tile_size=256, tile_overlap_min=64`:
     - `split_tiles(768)` → 4 rows; `split_tiles(1344)` → 7 columns (overlap 64–96 px) → **28 spatial tiles/chunk × 7 chunks = 196 tiles** [consistent with Phase-83 §2.1 and Phase-29];
     - **`_decode_tile_row` batches up to 4 tiles** (`max_tiles=4`, `tile_bytes=128 MB`): `torch.cat(4 tiles)` → ONE `ViT3DDecoder.forward` per 4-tile group → `.chunk(4)` → **56 group-forwards total** (7 rows × 2 groups × 7 chunks);
     - `ViT3DDecoder.forward` (public): seq per tile = 7·16·16 + 5 = **1797** tokens, dim 2048 (32 heads × 64), **36 blocks of full self-attention + gated-SiLU FFN** (`FeedForward` mult=4 → w1 2048→16384, w2 8192→2048), partial 3D RoPE, RMS norms; linears run through `mixed_precision_ops(int8_convrot, bf16)` (the checkpoint is `int8_convrot` [MEASURED filename; the mixed-precision route is public-source behavior for such checkpoints]);
     - attention call: `comfy.quant_ops.ck.int8_attention(...)` **only if** `COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE` — the owner venv has no comfy-kitchen, so the fallback is `optimized_attention(...)` (torch SDPA) + `torch.nan_to_num` [INFERRED from public source + venv contents; the exact SDPA kernel selected on torch 2.15+xpu (flash vs math/materialized) is unknown here → **[B70: torch-profiler op list, P84-B]**];
     - per chunk: `_finalize_pixels` (f32 de-norm + clamp) → blend with previous chunk overlap → `output_buffer.copy_` (all async on the in-order XPU queue).
   - `VAE.decode` tail: `pixel_samples.to(output_device).movedim(1,-1)` — a **non-contiguous (b,t,h,w,3) view** of the buffer. **No sync anywhere in decode()** → the 55.526 s timer can end ~0–2 s before the GPU actually drains the last queued tiles [INFERRED; the drain is paid at the next `.cpu()`; **[B70: `torch.xpu.synchronize()` before the timer stop, P84-A]**].
5. Back in `run_vae_stage` — **ALL UNTIMED**:
   `frames.min()/max()` (two 1.43 GiB XPU reductions + sync for the f-string) →
   `(frames.clamp(0,1)*255).round().to(torch.uint8).cpu()` (4 elementwise XPU passes ≈ 10 GB traffic + 384 MB D2H + full-queue drain/sync) →
   `np.save(frames_uint8.npy)` (**383,975,552 B** [MEASURED size]) →
   `from PIL import Image` + **5 preview PNGs** (1344×768) →
   `import av` → mux (h264 crf20/fast + AAC) → wav → `timings_vae.json`.
6. Timed audio: `audio_vae_load_s` **0.351 s** (file+init; fp32 DAC+BigVGAN) and `audio_vae_decode_s` **1.833 s** (GPU).
7. Timed `mux_s` **1.747 s** (CPU libx264; the `import av` just before it is untimed).
8. `total_s` **69.624 s** (from `t_total0`, i.e. includes steps 1–2); runner wall **70.968 s** → **1.343 s is process start + `import torch` + argparse** [MEASURED delta; p52 warm was 1.311 s — stable].

**Answer to "what implementation runs the 55.5 s":** the vendored ComfyUI **Python** VAE
(`comfy.sd.VAE.decode` → `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode_temporal` → `tiled_decode`
→ batched-4 `ViT3DDecoder.forward`), computed in **bf16** (int8-convrot linears), f32 output buffer,
**internal 256 px spatial tiling + 17-latent temporal chunking (not comfy's `decode_tiled_3d`)**,
weight staging included in the decode timer. **[MEASURED path + report §2.1; public-source structure]**

**Is the decode GPU-bound?** Yes: the Phase-83 `mon.log` xpu-smi timeline shows **util 100 %,
power 245–251 W, mem-read ≈ 455–465 GB/s + mem-write ≈ 375–381 GB/s (~835 GB/s combined) for the
whole decode stretch** (samples t+4.6 → t+57.4), vs 58 W / 0 % before and after [MEASURED].
(Interpretation of the 835 GB/s counter vs a FLOP model is open — see §3.4 caveat — but "GPU
saturated, not H2D/launch-starved" is solid.)

### 1.2 Gap attribution — the 10.518 s (and the 11.861 s stage-wall-level gap)

Definitions (from Phase-83 §3.2, kept): `timings-internal gap = total_s − (decode+audio+mux+2 loads) = 69.624 − 59.106 = 10.518 s`; `stage-wall-level gap = 70.968 − 59.106 = 11.861 s`; `stage wall − total = 1.343 s`.

**Direct evidence from mon.log (the decisive artifact):** the xpu-smi samples (2.2 s period, ~0.2 s
windows) show GPU util **0 %** at t+59.7, t+62.0 and t+64.3 between the last util-100 % decode sample
(t+57.4) and the util-91 % audio-decode sample (t+66.5). Bounded: the GPU is **idle ≥ ~4.6 s and
≤ ~8.8 s in exactly the untimed segment** (post-decode → audio start); best estimate **~6–7.5 s**.
The `host_mem.log` tail (26,138 → 24,796 MiB over the final ~15 s) matches the 384 MB uint8 copy +
384 MB npy page-cache + PIL buffers [MEASURED].

Ranked gap segments (p83 Run 1):

| # | Segment | Best estimate | Class | Evidence |
|---|---|---|---|---|
| 1 | **Post-decode CPU block: frames→uint8 (XPU ops+D2H+drain) + `np.save` 384 MB + PIL previews ×5 + PIL import** | **≈ 5.5–7.5 s** | dominant | [MEASURED] mon.log idle window bounded ≥4.6 s / ≤8.8 s exactly here; components [INFERRED]: XPU postprocess ~0.3–0.7 s (incl. async decode drain — see 1.1.4), np.save 0.5–2 s, PNGs 0.5–1.5 s, PIL import 0.2–0.5 s; residual ~2–3 s inside the window is unattributed at this granularity |
| 2 | `torch.load` latents + **first `import comfy.*` chain** (t_total0 → video-load start) | ≈ 0.7–1.5 s | inside `total_s` | [INFERRED] mon.log idle before decode-start minus the 1.343 s pre-`total` startup; **[B70: P84-A `t_comfy_import` / `t_load_latents` timers]** |
| 3 | `import av` (PyAV/ffmpeg) just before mux | ≈ 0.2–0.5 s | inside `total_s` | [INFERRED] (public import cost; sits between timed audio decode and timed mux) |
| 4 | post-mux wav+json+exit | ≈ 0.1–0.3 s | small | [INFERRED] |
| — | audio load 0.351 + audio decode 1.833 + mux 1.747 = 3.931 s | measured | named work, NOT gap | [MEASURED] |
| — | process start + `import torch` + argparse | 1.343 s | measured | [MEASURED] stage wall − total_s |

Sum: 5.5–7.5 + 0.7–1.5 + 0.2–0.5 + 0.1–0.3 ≈ **6.5–9.8 s vs the measured 10.518 s** — consistent
within the 2.2 s sampling granularity; the residual ~1–2 s needs the P84 segment timers.

**Verdict on the other reviewer's M1.4 gap hypothesis (their §1.2):**

| Their candidate | Phase-83 verdict |
|---|---|
| VAE weight load 2–4 s | **REFUTED** [MEASURED]: loads total 0.526 s (video 0.175 + audio 0.351); weight staging sits inside the decode timer anyway |
| Per-tile H2D/D2H 1–3 s | **not the gap**: all tile transfers are inside `video_vae_decode_s` (the gap is *outside* decode by definition) |
| DiT→VAE transition 1–3 s | **N/A**: `--stage vae` is a separate process by design (no DiT); the measured analogue is process start 1.343 s |
| Process/oneDNN init/JIT 0.5–1.5 s | partially confirmed: 1.343 s startup [MEASURED] + comfy import inside gap [INFERRED 0.7–1.5 s] |
| Unaccounted/measurement | the real dominator is the **untimed p11_run post-decode block** (~5.5–7.5 s) — which their static analysis could not see (they analyzed the C++ path) |

### 1.3 What only a B70 measurement can confirm (exact measurements)

- **[B70-P84-A]** per-segment timers (patch §3.1, `P11_VAE_TIMERS=1`, one gated run, same latents):
  `t_load_latents`, `t_comfy_import`, `t_video_load`, `t_decode` **with `torch.xpu.synchronize()` before
  the stop**, `t_uint8_d2h`, `t_np_save`, `t_previews`, `t_audio_load`, `t_audio_decode`, `t_av_import`,
  `t_mux`. Settles segments 1–4 to ±0.05 s and the async-drain question (decode timer vs true GPU end).
- **[B70-P84-B]** one-chunk `torch.profiler` pass (patch design §3.3): per-op table for ~1/7 of the
  decode — answers: (a) which SDPA kernel runs on torch 2.15+xpu (flash vs math/materialized);
  (b) int8-dequant share per linear; (c) elementwise/norm share; (d) op-dispatch density
  (56 group-forwards × 36 blocks × ~10 ops ≈ 20k dispatches).
- **[B70-P84-C]** `/tmp` filesystem type/throughput on the B70 (`df -T /tmp`; time a 384 MB write) —
  pins the np.save estimate (0.4 s on tmpfs vs 2–4 s on NVMe under writeback).
- **[B70]** `import comfy.sd` cold/warm cost (python `-X importtime` in the gated run).

### 1.4 Honest caveats

- mon.log sampling granularity is 2.2 s with ~0.2 s windows → the idle-window boundaries carry ±2.3 s;
  the sampler's last 1–2 samples are missing at cleanup (host_mem span 72.1 s vs mon span 68.8 s), so
  end-of-run boundaries come from host_mem + wall arithmetic.
- The xpu-smi mem-BW counters at t+0.0 and t+68.8 both read ~1.8 GB/s writes at 0 % util — treated as
  power-state transition artifacts, not evidence.
- The 835 GB/s combined counter vs my FLOP model (§3.4) does not decompose cleanly; it is possible
  the counters aggregate cache-level traffic, or that int8 dequant / non-flash SDPA multiply real DRAM
  traffic far above my model. P84-B's profiler decides; nothing below DEPENDS on resolving this.
- Run-to-run noise on this stage is ±1–2 s (p52 warm vs p83: total +1.889 s with zero source change)
  → any A/B claim needs the delta to exceed that, or paired runs.

---

## 2. Task 2 — ROII-ranked, low-risk optimizations (vendor path only)

Constraints honored by every proposal: gold parity gate `relL2 ≤ 0.0387 / cos ≥ 0.9994` (video pixels;
Phase-50 baseline, not re-measured in p83 — the p83 default frames become the A/B anchor for decode
toggles since the source is unchanged); all toggles default OFF (unset env = bit-identical legacy
behavior); **no new SYCL kernels anywhere** (pure torch/Python orchestration) → single in-order queue
preserved by construction, no WI/SLM surface; VRAM stays < 28 GiB (largest delta below is +~2–3.6 GB,
peak ≤ ~10 GB of 32 GB measured class).

**Saturation principle (kills several tempting ideas):** the decode window is GPU-saturated
(100 % util, ~835 GB/s). Overlapping GPU work INTO it (e.g. audio decode during video decode) adds
the audio GPU time back into the decode window — net ≈ 0. Only CPU/disk work (npy, PNGs, imports,
mux) overlaps productively, and only in the GPU-idle window after decode.

### ROII table

| # | Change | Where / toggle (default OFF) | Expected saving | Parity risk | Effort | ROII |
|---|---|---|---|---|---|---|
| 1 | **Async artifact writes**: `np.save` (384 MB) + 5 preview PNGs + PIL import moved to a worker thread started right after the frames D2H; joined after mux/wav (exceptions re-raised → gate still fails loudly) | `p11_run.py` only; `P11_VAE_ASYNC_IO=1` | **−1.5–4.0 s** (hides min(D_cpu, audio+av+wav+mux ≈ 4.4 s window)); artifacts byte-identical | **none to decode math** (artifacts only; mp4/wav inputs unchanged) | ~30 lines | ★★★★★ |
| 2 | **Audio-stage overlap**: audio VAE load+decode (0.35+1.83 s, GPU) on a worker thread started at the same point (GPU is idle there), join before mux | `p11_run.py`; `P11_VAE_AUDIO_THREAD=1` | **−1.8–2.2 s** (audio GPU time lands in the GPU-idle window; with #1 it overlaps the artifact thread's CPU work) | none (same in-order queue, independent tensors; join orders mux after audio; no new kernels) | ~25 lines | ★★★★☆ |
| 3 | **Segment timers** (measurement enabler for #4–#6 and gap closure): env-gated timers + `torch.xpu.synchronize()` inside the decode timer when measuring | `p11_run.py`; `P11_VAE_TIMERS=1` | 0 s (knowledge) | none (default off) | ~20 lines | ★★★★☆ prerequisite |
| 4 | **SDPA/attention backend alignment** — conditional: if P84-B shows the math/materialized SDPA kernel on XPU, force flash/efficient via `torch.nn.attention.sdpa_kernel` around the decode call (runner-level; no vendor edit) | `p11_run.py` + `P11_VAE_SDP_FLASH=1` (exact mechanics after P84-B) | **−5–15 s (conditional)** if attention currently materializes seq² scores (back-of-envelope: 32 heads × 1797² × 2 B × ~3–4 passes × 36 blocks × 196 tiles ≈ 6–9 TB → 7–11 s at the measured ~835 GB/s, plus kernel-efficiency upside; see the traffic caveat in §1.4) | **float-order change** → must re-pass the gate: toggle-frames vs p83-default-frames relL2 (expect ≲2e-3 for flash-vs-math) AND Phase-50 gold procedure; if it fails the gate → keep default off | small (after measurement) | ★★★★☆ conditional |
| 5 | **Tile-batch 4→8** (`max_tiles` env override in `_decode_tile_row`; halves group-forwards 56→28, M per GEMM 7188→14376) | vendor one-liner draft (§3.4); `P11_VAE_TILE_BATCH=8` | **−0–0.5 s** (GPU already bandwidth-saturated — this only trims dispatch; treat as opportunistic) | expected **bit-identical** per element (row-independent batched GEMM/SDPA; verify relL2 = 0 vs p83 frames) | tiny | ★★☆ |
| 6 | **Weight-dequant caching** (if P84-B shows per-linear int8→bf16 dequant re-done on all 56 group calls: dequant once → +3.6 GB bf16 resident, reuse across calls) | vendor `comfy.ops`/path change — design only until measured | −0.7–1.5 s (conditional) | exact same numerics (same dequant math, cached) → expect relL2 = 0 | medium vendor patch | ★★☆ conditional |
| 7 | **Streaming chunked mux** (vendor `decode_temporal` yields finalized chunks; runner D2H+encodes per chunk; mux+D2H hidden under the decode tail) | vendor + runner (Phase 85 design in §3.5) | −2–3 s | low-medium (same finalize math; canvas ordering fixed by chunk index) | larger | Phase 85 |
| — | ~~Tile enlargement 512/768 px~~ | — | **NEGATIVE on this path** — see refutation below | n/a | — | ✗ rejected |
| — | ~~Weight-resident VAE~~ | — | ≤ 0.5 s (loads measured 0.526 s, not 2–4 s) | none | — | ✗ rejected |
| — | ~~Audio decode during video decode~~ | — | ≈ 0 (GPU already saturated; interleaving re-adds audio time to the decode window) | — | — | ✗ rejected |
| — | ~~`R9700_VAE_PROFILE` / C++ `video_vae_gpu` toggles~~ | different (HIP-vocab) stack, not on this path | — | — | — | ✗ out of scope |

### Refutation: tile enlargement on the vendor path (important — contradicts M14-DECODE-NOTES §2.3)

`ViT3DDecoder` runs **full self-attention over the tile's whole token sequence** (public source:
`TransformerBlock.forward` → `attention()` → SDPA over seq). Per-tile FLOPs ≈ L·seq + A·seq² with
seq = 7·(tile/16)² + 5; from the layer dims (dim 2048, FFN 8192 gated, 36 blocks): linear ≈
134.2 MFLOP/token → 8.68 TFLOP per 1797-token tile, attention ≈ 0.95 TFLOP (≈10 %). Total decode
FLOPs ∝ tiles × f(seq):

| tile | seq/tile | tiles | total FLOPs (rel. 256 px) | overlap-pixel redundancy |
|---|---|---|---|---|
| 256 px (current) | 1 797 | 196 | 1.00× (≈1.89 PFLOP) | 1.78× |
| 512 px | 7 173 | 42 | **1.11×** (more!) | 1.52× |
| 768 px | 16 137 | 14 | **1.15×** (more!) | 1.14× |

The quadratic attention growth of fewer-but-longer tiles **outweighs** the linear-work saved from
less overlap recompute → larger tiles are a net **loss** even with a flash SDPA (flash changes
traffic, not FLOPs). This reverses M14-DECODE-NOTES's "−5–10 s" tile estimate, which was derived
from the C++ path's geometry (their own §2.3 VRAM note treats seq as linear). Context: ≈1.89 PFLOP
over 55.5 s ≈ 34 TFLOP/s effective bf16 — plausible for torch eager on this class of part, with
room but no pathology. Smaller effect also visible at the batching level, hence #5's low rating.
**[INFERRED from public-source structure + arithmetic; cheap B70 confirmation: P84-B per-op table at
256 px, and — only if ever needed — one `tile_size=512` run via a `MiniMaxH3VideoVAE(tile_size=…)`
constructor override in p11_run (no vendor edit needed: the constructor arg exists in public source).]**

### What the stack of #1–#2 delivers vs the ≤48–54 s target

Accounting (p83 → with #1+#2+#3, no decode change): 1.343 (start) + ~1.0 (imports) + 0.175 (load)
+ **55.526 (decode, unchanged)** + ~0.5 (uint8+D2H) + max(audio 2.18, artifacts ≈4.4 window) + mux
1.747 + ~0.5 ≈ **66.5–68.5 s** (−2.5 to −4.5 s). **The ≤48–54 s target is NOT reachable by
p11_run-side work alone** — it requires a decode-interval win, which is exactly #4 (conditional,
−5–15 s → ≈ 52–62 s) and possibly #6. Decision gate: P84-B profiler → pick #4/#6 → single-toggle
gated runs with the parity procedure in VERIFICATION-P84-85.md.

---

## 3. Patch drafts / designs (drafts only — nothing applied, nothing committed)

- §3.1 `patches/p11_vae_stage_p84.patch` — runner-level #1+#2+#3 (unified diff against
  `work/xpu/phase11/p11_run.py` md5 5e63083b…; apply on a `/tmp/xuan-xpu-p84` `cp -a` copy).
- §3.2 `patches/vendor_decode_batch.patch` — #5 vendor one-liner (low priority; only if a vendor
  touch happens anyway).
- §3.3 `patches/SDPA-PROBE.md` — #4 probe design (profiler first, then the toggle).
- §3.5 streaming-mux design sketch (Phase 85) — inside VERIFICATION-P84-85.md.

## 4. Questions this analysis answers / cannot

Answers: which implementation runs 55.5 s (vendor ComfyUI Python, bf16, internal 196-tile tiling,
weight staging inside the decode timer); where the 10.5 s gap lives (post-decode p11_run CPU block
dominates: ~5.5–7.5 s directly evidenced by the GPU-idle window; imports ~1–2 s; loads refuted as a
factor); which M14 C++-path estimates transfer (none of tile/weight/overlap do as-is; the C++ patch
stays un-integrated and does not apply to this path).
Cannot answer without B70: exact SDPA kernel + dequant share inside decode (P84-B); the np.save
filesystem cost (P84-C); the residual 1–2 s inside the idle window (P84-A timers); whether #4's
saving materializes (probe then A/B).
