# Phase 85 — NIMNIM host-side VAE toggles (async artifact writes / audio thread) + optional SDPA probe (item 350, Roadmap M1.4)

Single gated B1 run on B70 of the Phase-52 VAE stage (`xpu/phase11/p11_run.py --stage vae`
→ vendored ComfyUI `comfy.sd.VAE.decode`) on the bit-identical p82 default latents
(sha256 a211c114…, 124f / 1344×768), with the NIMNIM host toggles patch applied to a copy
of the p83 tree (`/tmp/xuan-xpu-p85`, `cp -a /tmp/xuan-xpu-p83`):
`P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1` (defaults OFF in the tree).
Optional B2: one gated SDPA-backend probe (1 chunk of 7 latents under `torch.profiler`).

## B1 — `p85_vae_host_async_audio_timers_124f` (rc=0, GATE PASS)

| item | Phase 83 | Phase 84 | **B1** |
|---|---:|---:|---:|
| wall_s | 70.968 | 68.860 | **65.747** |
| total_s | 69.624 | 67.579 | **62.208** |
| video_vae_decode_s | 55.526 | 55.417 | **55.415** |
| mux_s | 1.747 | 1.701 | **1.632** |
| timings-internal gap | 10.518 | 8.452 | **3.027** |
| VRAM peak MiB | 6,296 | 6,296 | **6,296** |
| host avail min MiB | 24,796 | 25,769 | **23,959** |
| resets / oops / oom / zombies | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** |

B1 `p84_segments` (s): t_load_latents 0.0084, t_comfy_import 2.3272 (cumulative from t_total0;
import-only 2.3188), t_video_load 0.1711, t_decode 55.4155, t_uint8_d2h 0.3852,
**t_np_save 4.7874**, **t_previews 1.0860**, t_audio_load 0.1502, t_audio_decode 1.8124,
t_av_import 0.0263, t_mux 1.6322. Gap 3.027 = comfy import 2.319 + uint8 0.385 + av 0.026
+ residual 0.297. np_save + previews (5.873 s) are on the artifact thread; audio
load+decode (1.963 s) are on the audio thread. wall − total = 3.539 s (p84 1.281):
the artifact-thread join happens after `total_s`, so part of the threaded work lands
there (accounting, not a regression; wall −3.11 s is the net win vs p84).

**Output parity: byte-identical to the Phase-83/84 anchors** — mp4 3a4c13da…, wav d5bb3569…,
frames_uint8.npy 75ce3e6a…, all 5 previews equal (see `runs/.../out/sha256sums.txt`).
Async/thread orchestration does not change any output byte; gold parity unchanged.

## B2 — `p85_sdpa_probe_chunk1_124f` (rc=0, GATE PASS)

`p85_sdpa_probe.py`: part A standalone `F.scaled_dot_product_attention` on the VAE attention
shape (1, 32, 1797, 64) bf16 xpu, default + `sdpa_kernel(...)` attempts; part B one-chunk
(`video_latent[:, :, :7]` → 1 temporal chunk, 28 tiles / 8 group-forwards) decode under
`torch.profiler(activities=[CPU, XPU])`. wall 39.620 s; part B decode_s 10.109 s
(profiled; ~28 % profiler overhead vs ~7.9 s/chunk unprofiled), frames finite, [0,1];
VRAM peak 6,302 MiB; resets/oops/oom/zombies 0→0.

Key result: **XPU default SDPA is already the fused attention path**
(`aten::_scaled_dot_product_fused_attention_overrideable` → `micro_sdpa` kernel), not math.
Attention device time = 366.533 ms / 288 calls (3.6 % of the profiled 10.109 s; ×7 ≈ 2.57 s
of the 55.4 s decode, ~4.6 %). Forcing `FLASH_ATTENTION` → `aten::_scaled_dot_product_flash_attention`
(standalone 0.446 ms vs default 0.731 ms → optimistic upper bound ~1.0 s).
`EFFICIENT_ATTENTION` is NOT supported on XPU → falls back to math (6.506 ms, ~9× slower);
`MATH` 6.378 ms. **⇒ ROII #4 (SDPA −5–15 s) is rejected**; the toggle stays default-OFF.

## Files here

- `scripts/`: `p85_run_vae.sh` (B1 gated runner; env-snapshot ordering fixed vs the B70 copy),
  `p85_run_sdpa_probe.sh` (B2), `p85_sdpa_probe.py` (B2 probe), `p82_mon_summ.py`,
  `p85_host_smoke.py` (host-only mock attempt — incomplete; see report §2.3).
- `runs/p85_vae_host_async_audio_timers_124f/`: `run.log`, `gate.log`, `env_snapshot.txt`,
  `effective_env_note.txt`, `mon.log`, `mon_summary.json`, `host_mem.log`, `rc.txt`, `wall.txt`,
  `out/timings_vae.json`, `out/sha256sums.txt`.
- `runs/p85_sdpa_probe_chunk1_124f/`: `sdpa_probe.json`, `run.log`, `gate.log`, `env_snapshot.txt`,
  `mon.log`, `mon_summary.json`, `host_mem.log`, `rc.txt`, `wall.txt`.
- Large outputs (frames_uint8.npy 384 MB, mp4 5.43 MB, wav 662 KB, preview×5) stay on B70 under
  `/tmp/xuan-xpu-p85/runs/p85_vae_host_async_audio_timers_124f/out/` (not in git).

See `XPU_PORT_PHASE85.md` for the full report and `xpu/phase85/patches/` for the NIMNIM patch,
the applied diff, and the notes.
