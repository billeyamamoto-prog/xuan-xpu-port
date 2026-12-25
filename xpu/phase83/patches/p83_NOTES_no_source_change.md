# Phase 83 (item 320) — patches / source-change note

**No source change was made in this phase.** The p83 task is a *baseline / profiling*
measurement of the Phase-52 VAE stage, not a kernel change.

## What was used (read-only, unmodified)

| tree | path (B70) | md5 |
|---|---|---|
| p83 tree | `/tmp/xuan-xpu-p83` (= `cp -a` of `/tmp/xuan-xpu-p82`) | — |
| libp10dit.so (not loaded by `--stage vae`) | `/tmp/xuan-xpu-p83/build/libp10dit.so` | 7451dda597980f80c4d8cfe64706d4e7 |
| p11_run.py (vae-stage driver) | `/tmp/xuan-xpu-p83/work/xpu/phase11/p11_run.py` | 5e63083b56c395d4cbbd0c160a875b31 |
| p8_run.py (helpers) | `/tmp/xuan-xpu-p83/work/xpu/phase8/p8_run.py` | 524e57e29f4a09758139ad93b4fd2509 |
| p6_layout.py | `/tmp/xuan-xpu-p83/work/xpu/phase6/p6_layout.py` | b1218f16ee53b4734ce98541a917592a |
| latents (p82 default, bit-identical anchor) | `/tmp/xuan-xpu-p83/runs/p82_default_res8/out/final_latents.pt` | sha256 a211c114… |

## What is new (scripts only, no source edits)

- `p83_run_vae.sh` (md5 e19ee0e8b57f09296e9fbb6d6fec3bff): gated VAE-stage runner
  (`p11_run.py --stage vae --te-dir … --out-dir … --latents-pt …`), same gate/monitor
  pattern as `p82_run_cell.sh` (baseline resets/oops/oom/zombies must be 0; 2 s
  xpu-smi sampler + 2 s host MemAvailable sampler; `timeout -k 45 --signal=INT 900`;
  before/after gate snapshot; single process; no retry).
- `p83_env_snapshot.sh`: env / md5 / latent sha256 snapshot.
- `p82_mon_summ.py` (copied unchanged from p82): monitor summary parser.

## Profiling knobs — what exists and what does NOT

- `R9700_VAE_PROFILE` **exists only in the worktree `src/codecs/video_vae/video_vae_gpu.cpp:386`
  and `video_vae.hpp:534`** (the old HIP/ROCm-vocabulary path; prints
  `[Profile] H2D | ViT+Unpatch | D2H | TileBlendCPU | FinalizeCPU` per call, and adds
  `hipStreamSynchronize` before reading the clock when enabled).
- That library is **not in `/tmp/xuan-xpu-p82` / `/tmp/xuan-xpu-p83`** (no VAE libs, no
  build flags, no driver there), and the **Phase-52 VAE path actually used by
  `p11_run.py --stage vae` is the vendored ComfyUI Python path**
  (`/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/sd.py:1339 decode()`,
  `comfy/ldm/minimax/vae.py: MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_decode_tile_row`).
  The vendored ComfyUI has **no** `R9700_VAE_PROFILE` / `VAE_PROFILE` grep hit.
- Therefore **`R9700_VAE_PROFILE=1` as-is cannot produce a per-stage breakdown of the 55.5 s
  Phase-52 decode** without rebuilding the old HIP-vocabulary CUDA-style library (not built
  this phase; it was a separate stack — see `XPU_PORT_PHASE29.md`: 274.85 s standalone vs
  55.37 s ComfyUI-path in Phase 52), and the vendor tree is read-only.

## M1.4 patch set found in bot-2 staging (NOT applied, NOT compiled, NOT run)

`/home/node/.orca/bots/bot-2/m14_patch/patches/` (read-only, outside the worktree):
`m14_vae_decode_combined.patch`, `m14_vae_perf_opt_{cpp,hpp}.patch`,
`m14_video_vae_gpu_cpp.patch`, `m14_p11_run_py.patch` — these touch
`vae_perf_opt.{cpp,hpp}` (`format_tag::any` toggle `use_conv3d_any`),
`video_vae_gpu.cpp` (`P10_VAE_TILE_SIZE` 512/768 + 28 GiB fail-closed),
`p11_run.py` (`setdefault` for `P10_VAE_*` toggles). They are **for the
`xpu/phase40/work/xpu-vae-perf-opt` / `src/codecs/video_vae` HIP-vocabulary stack**,
not for the vendored ComfyUI path used by `p11_run.py --stage vae`; they were not applied
in Phase 83 (see `XPU_PORT_PHASE83.md` §5 for the Phase-84 plan).
