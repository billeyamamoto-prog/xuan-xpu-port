# Phase 86 — vendored ComfyUI VAE decode INTERNAL profiling (item 360, Roadmap M1.4)

Single gated B70 run of the Phase-52 VAE stage (`p11_run.py --stage vae` → vendored ComfyUI
`comfy.sd.VAE.decode` → `MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode`), on the
bit-identical p82 default latents (sha256 a211c114…, 124f / 1344×768), with the env-gated
decode-internal profiler (`P86_VAE_DECODE_PROF=1`, default OFF) and the byte-identical vendor
snapshot copy in `/tmp/xuan-xpu-p86/vendor_snapshot/ComfyUI` (same md5s as the owner vendor tree;
owner files untouched/read-only). The p86 tree is the p85 tree (NIMNIM host toggles applied to
`p11_run.py`, default OFF) plus the p86 profiler hooks.

## Result (1 run, GATE PASS)

| item | Phase 85 | **p86** |
|---|---:|---:|
| wall_s | 65.747 | **65.372** |
| total_s | 62.208 | **61.613** |
| video_vae_decode_s | 55.415 | **55.407** |
| mux_s | 1.632 | 1.585 |
| timings-internal gap | 3.027 | **2.569** |
| VRAM peak MiB | 6,296 | **6,329** |
| host avail min MiB | 23,959 | **24,610** |
| power peak / temp | 252 W / 56·66 °C | **254 W / 56·64 °C** |
| resets / oops / oom / zombies | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** |
| outputs | byte-identical anchors | **byte-identical** (mp4 3a4c13da…, wav d5bb3569…, frames 75ce3e6a…, 5 previews) |

## decode 55.407 s internal breakdown (CPU enqueue wall; % of decode_s)

- `v.tiled_decode` (7 chunks; CPU enqueue) **4,175.42 ms (7.54 %)** → the other **51,231.5 ms
  (92.46 %)** is device-async queue wait (GPU-bound).
- `vu.forward` (56 batched-4 group-forwards) 4,097.89 ms; `vu.block_forward` 2,016 calls /
  3,864.40 ms (1.917 ms/block); `vu.post_attention` 2,176.55; `vu.attend` 1,681.47
  (rms_rope 536.98 + attention 143.10 + to_qkv lin ~1,001.4); `vu.ff_forward` 1,471.45;
  `vu.rms_rope` 536.98; `vu.attention` 143.10.
- int8 linear path: `op.linear_input_act` 3,112.54 ms / 8,064 calls (4 linears per block) →
  `op.tw8.linear_input_act` 2,897.53 → `op.ck.int8_linear` 2,875.74 → children
  **`op.eager.quantize_int8_rowwise` 1,007.30** + `op.eager.int8_matmul_accumulate` 482.23 +
  `op.eager.rotate_activation` 322.07 + `op.eager.apply_input_act` 207.84 + `apply_residual` 42.11
  + `build_hadamard` 14.22 = 2,075.76 → **unaccounted 799.94 = eager int8_linear body**
  (weight `.to().contiguous()`, `weight.T.contiguous()`, scale-back loop incl. cat, bias add).
- `op.cast_bias_weight` 103.38 ms (12,096 calls); `op.mm.load_models_gpu` 407.95 ms (one-time);
  `vu.create_token_ids` 31.47; `proj_out` 24.10; `x_embedder` 13.46; `norm_out` 1.89;
  `unpatchify` 1.00; `_finalize_pixels` 0.38.
- plan: pad 0 / 7 chunks / 28 tiles per chunk / **196 tiles total**; tile_size 256;
  y_idx [0,160,336,512], x_idx [0,176,352,528,704,896,1088].
- Phase 85 B2 device-side (per chunk, torch.profiler, profiled 10.109 s/chunk): `_int_mm`
  979.8 ms/chunk, `_to_copy` 2,119.8, `mul` 1,528.9, SDPA 366.5, rms_rope 694.2 → the device
  side is dominated by int8 GEMM + the eager int8-linear elementwise path (quantize / rotation /
  scale-back), not by SDPA.

**XPU fact**: `comfy_kitchen.registry.get_implementation("int8_linear", …)` on XPU selects the
**eager** backend (no triton int8_linear); the eager `int8_linear` does **no weight dequant**
(weights are int8) — ROII #6's "weight-dequant cache" is therefore not applicable; what exists is
per-call weight `.to().contiguous()` / `weight.T.contiguous()` and per-call activation quantize +
rotation + scale-back.

## Files here

- `scripts/p86_run_vae.sh` (md5 564f40cc…) — gated runner: baseline gate (resets/oops/oom/zombies
  must be 0) → 2 s xpu-smi + 2 s host MemAvailable samplers → `timeout -k 45 --signal=INT 900` →
  exports `P86_VAE_DECODE_PROF=1 P86_VENDOR=$R/vendor_snapshot/ComfyUI P11_VAE_TIMERS=1
  P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1` → env snapshot (after exports) → before/after gate;
  no retry. `scripts/NOTE-md5.txt` — md5s.
- `runs/p86_decode_profile_default_124f/`: `p86_decode_profile.json` (and `out/` copy),
  `timings_vae.json`, `run.log`, `gate.log`, `env_snapshot.txt`, `mon.log`, `host_mem.log`,
  `mon_summary.json`, `rc.txt`, `wall.txt`, `out/sha256sums.txt`.
- Large outputs (frames_uint8.npy 384 MB, mp4 5.43 MB, wav 662 KB, preview×5) stay on B70 under
  `/tmp/xuan-xpu-p86/runs/p86_decode_profile_default_124f/out/` (not in git).

See `XPU_PORT_PHASE86.md` for the full report and `xpu/phase86/patches/` for the instrumentation
diff (env-gated, default OFF) and the README.
