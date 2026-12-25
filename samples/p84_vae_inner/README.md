# Phase 84 — p11_run / vendored ComfyUI VAE inner profiling (item 340, Roadmap M1.4)

Single gated GPU run on B70 of the Phase-52 VAE stage
(`p11_run.py --stage vae` → vendored ComfyUI `comfy.sd.VAE.decode` →
`MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode`), on the bit-identical
p82 default latents (sha256 a211c114…, 124f / 1344×768), with the env-gated
profiling patch (`P84_VAE_PROFILE=1`, default OFF) and the byte-identical
vendor snapshot copy in `/tmp/xuan-xpu-p84/vendor_snapshot/ComfyUI`
(same md5s as the owner vendor tree; owner files untouched/read-only).

## Result (1 run, GATE PASS)

| item | value |
|---|---|
| tag | `p84_vae_profile_default_124f` (rc=0, wall 68.860 s; Phase-83 = 70.968 s) |
| video VAE load / decode | 0.116 s / **55.417 s** (Phase-83 0.175 / 55.526) |
| audio VAE load / decode | 0.078 s / 1.816 s (Phase-83 0.351 / 1.833) |
| mux | 1.701 s (Phase-83 1.747) |
| timings_vae total | 67.579 s (Phase-83 69.624) |
| timings-internal gap (total − decode − audio − mux − loads) | **8.452 s** (Phase-83 10.518) |
| wall − timings total | 1.281 s (process start; Phase-83 1.343) |
| VRAM peak / avg | 6,296 MiB / 5,763 MiB |
| host MemAvailable min / max | 25,769 / 29,072 MiB |
| power peak / avg | 252 W / 206.8 W |
| temp core / mem peak | 56 / 66 °C |
| util peak / avg | 100 % / 79.4 % |
| resets / oops / oom / zombies | 0→0 / 0→0 / 0→0 / 0→0; healthy 3→3 |
| outputs (B70 `/tmp/xuan-xpu-p84/runs/p84_vae_profile_default_124f/out/`) | mp4 5,429,415 B sha256 3a4c13da…; wav 662,444 B sha256 d5bb3569…; frames_uint8.npy 383,975,552 B sha256 75ce3e6a…; previews ×5 **byte-identical to Phase-83** |

## Profiling breakdown (P84_VAE_PROFILE=1; from run.log `[p84-prof]` lines)

| span | n | total ms | note |
|---|---:|---:|---|
| `t3.latents_torch_load` | 1 | 8.99 | `torch.load(final_latents.pt)` |
| `t3.sys_path_comfy_import` | 1 | 1,829.9 | import comfy.sd/utils/model_management (CPU) |
| `t3.video_vae_load_file` | 1 | 10.4 | safetensors load (CPU) |
| `t3.video_vae_construct` | 1 | 105.2 | `comfy.sd.VAE(...)` construct |
| `t3.video_latent_to_device` | 1 | 3.98 | `.to(xpu, f32)` |
| **`t3.video_vae_decode_full`** (`sd.decode` n=2: video 55.41 + audio 1.82 = 57.23) | 1 | **55,412.8** | the decode (wall) |
| ↳ `v.decode` | 1 | 55,077.5 | |
| ↳ `v.decode_temporal` | 1 | 55,027.3 | |
| ↳ `v._adaptive_decode` / `v.tiled_decode` | 7 | 4,146.3 | **CPU-side enqueue** wall of the tile loop (7 chunks) |
| ↳ `v._decode_pixels` | 56 | 4,080.9 | (28 tile-rows … batched) |
| ↳ `vu.forward` | 56 | 4,062.9 | ViT3DDecoder.forward per batched call |
| ↳ `vu.block_forward` | 2016 | 3,838.6 | 36 blocks × 56 calls |
| ↳ `vu.post_attention` | 2016 | 2,177.0 | to_out + FF (nested) |
| ↳ `vu.attend` | 2016 | 1,653.7 | |
| ↳ `vu.ff_forward` | 2016 | 1,495.1 | |
| ↳ `vu.rms_rope` | 2016 | 529.1 | |
| ↳ `vu.attention` | 2016 | 147.3 | |
| ↳ `v._finalize_pixels` | 8 | 0.36 | |
| `t3.frames_to_uint8_cpu` | 1 | 377.4 | `(frames.clamp(0,1)*255).round().to(uint8).cpu()` |
| **`t3.np_save_frames_uint8_npy`** | 1 | **4,761.1** | **384 MB write = 80.7 MB/s — the biggest single gap item** |
| `t3.previews_pil_png` | 1 | 1,089.2 | 5 PNGs ≈ 218 ms each |
| `t3.audio_vae_load_file` / construct | 1 | 6.1 / 71.8 | |
| `t3.audio_latent_to_device` | 1 | 0.31 | |
| `t3.audio_vae_decode_full` | 1 | 1,815.9 | |
| `t3.mux_pyav` | 1 | 1,701.0 | video encode loop 1,656.3 / audio encode 43.9 / close 0.07 |
| `t3.wav_pcm_convert` / `t3.wav_write` | 1 | 0.34 / 0.54 | |

## Gap decomposition (timings-internal gap 8.452 s)

| item | s |
|---|---:|
| comfy import (`sys_path_comfy_import`) | 1.830 |
| frames→uint8→CPU | 0.377 |
| **np.save 384 MB** | **4.761** |
| previews (5 PNG) | 1.089 |
| residual (= audio_out.detach().cpu / json / prints / timing overhead) | 0.395 |
| **sum** | **8.452** |

`wall − timings total = 1.281 s` = process start (python+torch import) + log lines;
`decode` itself 55.417 s with only **4.146 s CPU enqueue (7.5 %)** → the decode is
93 % device async time, **not** Python/copy overhead.

## Files here

- `scripts/p84_run_vae.sh` (md5 247e6f80…) — gated runner: baseline gate (resets/oops/oom/zombies must be 0) →
  2 s xpu-smi + 2 s host MemAvailable samplers → `timeout -k 45 --signal=INT 900` →
  `P84_VAE_PROFILE=1 P84_VENDOR=$R/vendor_snapshot/ComfyUI` → before/after gate; no retry.
- `scripts/p82_mon_summ.py` — monitor parser (same as p82/p83).
- `logs/run.log` (full run log with `[orch]` + `[p84-prof]` + `P84_PROF` JSON line),
  `gate.log`, `env_snapshot.txt`, `mon_summary.json`, `rc.txt`, `wall.txt`,
  `out_sha256_and_timings.txt`, `p84_health_baseline.out`, `p84_health_final.out`.
- Large outputs (frames_uint8.npy 384 MB, mp4 5.43 MB, wav 662 KB, preview×5) stay
  on B70 under `/tmp/xuan-xpu-p84/runs/p84_vae_profile_default_124f/out/` (not in git).

See `XPU_PORT_PHASE84.md` for the full report and `xpu/phase84/patches/` for the
instrumentation diff (env-gated, default OFF) and the vendor snapshot note.
