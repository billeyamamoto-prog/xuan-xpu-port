# P84/P85 verification plan — vendor ComfyUI VAE path (gated, one run per step, no retry)

Baseline to beat (Phase 83, `/tmp/xuan-xpu-p83`, latents sha256 a211c114…, GATE PASS):
**stage wall 70.968 s** = video load 0.175 + decode 55.526 + audio load 0.351 + audio decode 1.833
+ mux 1.747 + timings gap 10.518 + startup 1.343; VRAM peak 6,296 MiB; mp4 sha256 3a4c13da…,
wav d5bb3569…, frames_uint8.npy 75ce3e6a… (all three are the byte-exact A/B anchors).

Every step reuses the Phase-83 runner pattern (`p83_run_vae.sh` in ref-m14): baseline
resets/oops/oom/zombies must be 0 → 2 s xpu-smi + 2 s host-MemAvailable samplers →
`timeout -k 45 --signal=INT 900` → after-gate → PASS/FAIL, no retry. Tree discipline:
`cp -a /tmp/xuan-xpu-p83 /tmp/xuan-xpu-p84`, apply drafts there only, owner vendor/venv untouched,
nothing committed. Run-to-run noise on this stage is ±1–2 s → treat savings below that as noise.

Order is by dependency, not just ROII: Step 1 (timers) explains the gap; Step 2 (profiler) gates the
decode levers; Steps 3–4 are the unconditional wins; Step 5 is the conditional decode lever;
Step 6 the opportunistic vendor toggle; Phase 85 items last.

| # | Step (one gated run each unless noted) | Toggle/env | What to measure | Expected result (decision rule) |
|---|---|---|---|---|
| 1 | **P84-A segment timers** — apply `p11_vae_stage_p84.patch`, run with `P11_VAE_TIMERS=1` only | `P11_VAE_TIMERS=1` | `timings_vae.json` `p84_segments`: t_load_latents, t_comfy_import, t_video_load, t_decode (now sync-inclusive), t_uint8_d2h, t_av_import, t_mux; cross-check vs mon.log idle window | Gap 10.518 s decomposes to: t_comfy_import 0.7–1.5 s, t_uint8_d2h 0.3–0.7 s (incl. drain), t_np_save+t_previews 1–4 s (out of band here: they run inline), residual <1 s. **If t_decode grows by ≥1 s vs 55.526 → the async-drain theory is confirmed** (the legacy timer under-counted the GPU tail). If the residual is >2 s → hunt further (e.g. mm import, allocator) before Step 3. |
| 2 | **P84-B one-chunk torch profiler** — trim latents to 7 temporal frames (`video_latent[:, :, :7]`, audio untouched) in a COPY, profile the decode (SDPA-PROBE.md Step 1) | profiler env (per patch) | per-op table for 28 tiles / 8 group-forwards: SDPA kernel name (flash vs math), dequant kernels, GEMM share, launch count | **Decision gate for #4/#6**: math/materialized SDPA → Step 5 armed; flash already → #4 dead (say so honestly; ≤48–54 s then needs Phase-85 items). Dequant ≥ ~15 % of op time → #6 armed. GEMM share ≥ ~70 % with flash → decode is healthy compute; only orchestration wins remain. |
| 3 | **P84-C async artifacts + audio overlap** — same patch, `P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1` (+ `P11_VAE_TIMERS=1` for the segment view) | both thread toggles | stage wall; t_np_save, t_previews (now out-of-band), t_audio_load/decode (threaded); artifact sha256 vs p83 (mp4/wav/npy/PNGs) | **Stage wall 70.968 → 66.5–68.5 s** (−2.5 to −4.5 s). Artifacts **sha256-identical** (mp4 3a4c13da…, wav d5bb3569…, npy 75ce3e6a…, 5 PNGs byte-equal) — any byte drift = STOP and report (something changed the pixels). Gate PASS (resets 0→0 etc.). If saving < 1.5 s: the GIL/PNG-encode contention theory — check t_previews vs t_audio overlap in the segment timers, then decide whether to also move the wav write into the artifact thread. |
| 4 | **P84-D default-off regression check** (same patched tree, ALL toggles unset) | none | stage wall + artifact sha256 | Must reproduce p83 byte-for-byte (mp4/wav/npy identical) and wall within ±2 s noise — proves the patch is inert by default. Cheap insurance before relying on the toggles. |
| 5 | **P84-E SDPA flash toggle** (ONLY if Step 2 showed math/materialized) — add the Step-2 wrapper from SDPA-PROBE.md to the p84 p11_run copy | `P11_VAE_SDP_FLASH=1` (+ TIMERS for segments) | decode wall; frames parity: relL2/cos vs **p83 frames anchor** (same latents!) + Phase-50 gold procedure; VRAM | **Decode 55.5 → 40–50 s** if the traffic model holds; stage ≈ 52–62 s. Parity: relL2 ≲ 2e-3 / cos ≥ 0.9999 vs p83 anchor AND gold gate relL2 ≤ 0.0387 / cos ≥ 0.9994. Fail either → toggle stays OFF, report, no retry. |
| 6 | **P84-F tile-batch 8** (opportunistic; only if a vendor touch is accepted at all) — apply `vendor_decode_batch.patch` to the p84 VENDOR COPY | `P11_VAE_TILE_BATCH=8` | decode wall; VRAM peak; frames relL2 vs p83 anchor | Expected **relL2 = 0** (bit-identical batching) and −0–0.5 s (bandwidth-saturated — treat <0.5 s as noise-level); VRAM ≤ ~9.5 GiB < 28. If relL2 ≠ 0 → the batching is not row-independent on this backend → reject. |
| — | P84-C′ (optional micro): in-place postprocess variant `(frames*255).clamp_(0,255).to(uint8)` … note: keep the exact legacy op order when measuring; only adopt if t_uint8_d2h in Step 1 shows ≥0.3 s and parity is bit-exact | runner-level | t_uint8_d2h | −0.1–0.3 s; skip unless Step 1 shows the segment matters. |

**P84 exit criteria:** the gap is explained to <1 s; #1+#2 shipped behind default-off toggles with
byte-identical artifacts (expected stage ≈ 66.5–68.5 s); a written decision (armed/rejected) for #4
and #6 from the profiler; gates clean throughout (resets/oops/oom/zombies 0→0 every run, no retry).

## Phase 85 (only after P84 evidence)

| # | Item | Prereq | Expected | Verification |
|---|---|---|---|---|
| 1 | **Streaming chunked mux** — design sketch: vendor `MiniMaxH3VideoVAE.decode_temporal` already finalizes+writes per chunk (`write_part`); expose a per-chunk hook (subclass or optional callback arg, default None → legacy path) so p11_run can uint8-convert + D2H + feed PyAV per chunk | P84-A timers confirm D2H+postprocess ≈ ≥0.5 s and mux ≈ 1.7 s; vendor-touch accepted | −2–3 s (mux + most of the 384 MB D2H hidden under the decode tail) | mp4/wav byte-compare vs p83 (h264 per-chunk encode CAN change bitstream framing vs single-pass — if bytes drift, fall back to frame-exact compare: decode mp4 → frames, require uint8 equality); parity gate as P84-E |
| 2 | **Weight-dequant cache** (ROII #6) if P84-B armed it | P84-B | −0.7–1.5 s; +3.6 GB VRAM (peak ~10 GiB < 28) | frames relL2 = 0 expected (same math, cached dequant); VRAM + wall recorded |
| 3 | **Re-audit tile size** only if a future checkpoint changes the decoder structure (e.g. Sol/noncausal decoder tiles differently) — today's refutation stands for the stock path | — | — | — |
| 4 | **kitchen int8 attention** — NOT available on the owner venv (no comfy-kitchen); would be a venv change → out of scope for M1.4 unless the owner changes the venv policy | owner decision | unknown | n/a here |

## Target math (honest summary)

- p11_run-side wins only (#1+#2, both low-risk): **70.97 → ~66.5–68.5 s**.
- + conditional SDPA lever (#4) if armed: **→ ~52–62 s**.
- + Phase-85 streaming mux: **→ ~50–60 s**. The roadmap's ≤48–54 s needs the SDPA lever to land at
  the optimistic end AND the mux stream — achievable only if P84-B shows materialized attention;
  otherwise report the bandwidth-saturated decode as the floor and re-scope the target with evidence.

## Parity anchors available right now (no new gold run needed)

- p83 default-path frames (`75ce3e6a…`) + mp4/wav — same latents (a211c114…), same source ⇒ the
  correct A/B anchor for every toggle; byte-equality expected for default-off and orchestration-only
  toggles (#1/#2), relL2 gate for order-changing toggles (#4), relL2=0 expectation for #5/#6.
- Phase-50 gold procedure (relL2 ≤ 0.0387 / cos ≥ 0.9994) remains the outer gate; a fresh 124f gold
  dump (~45 min CPU per Phase-15 precedent) is optional, only if the roadmap wants a new absolute
  reference — not required for the toggles above.
