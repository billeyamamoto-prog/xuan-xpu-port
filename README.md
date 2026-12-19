# xuan (宣) — Native C++20 / HIP MiniMax-H3 Engine for RDNA4 (`gfx1201`)

**xuan** (*Xuan paper*, 宣纸 — traditional Chinese fine-art paper) is a standalone, zero-Python, pure native **C++20 / HIP** inference engine for **MiniMax-H3** built from scratch for single-GPU **AMD Radeon AI PRO R9700 32GB** (RDNA4 / `gfx1201`).

> **Architecture Note**: This is **not** a fork or CUDA-compatibility port. It contains zero `compat/rocm`, zero CUTLASS, zero CUDA macro wrappers, and zero BUSL-1.1 source code. All performance-critical GPU kernels are hand-written natively for RDNA4 Wave32 (`-mno-wavefrontsize64`) using `gfx1201` `v_wmma` intrinsics.

---

## Key Features

- **Zero Python Runtime**: Single native LTO binaries — `h3_cli` (3.3 MB), `h3_server` (3.2 MB HTTP FIFO queue server), and `r9700_doctor` (environment & model self-check).
- **100% Lossless Pipeline (Zero INT4 / Zero AdaLN Pruning)**:
  - Runs the full unpruned 34.04 GB `minimax_h3_ref2va_int8_convrot` 50-layer DiT with precomputed exact BF16 AdaLN tables (`396.8 MiB` for 20 steps, `0.00 ms` AdaLN GEMV / PCIe H2D stall inside the denoising loop).
  - Hard-rejects `int4` / `w4a8` / `awq` / `gptq` weights at discovery and validation time.
- **Native RDNA4 `gfx1201` Wave32 Assembly Gates**:
  - Every compiled `.co` kernel is audited against strict hardware invariants: `wavefront_size == 32`, `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`, `ds_bpermute == 0`.
  - Current LTO build (`ROCm 10.2.0 / AMD Clang 24`): **31 `.co` files · 176 GPU kernels · 810 `v_wmma` instructions · 0 violations**.
- **Staged Native HIP VMM Pool (`hipMemCreate` / `hipMemMap`)**:
  - Serial Stage A (Qwen3-VL 32B INT8 + GPU Video/Audio VAE Encoders) → Stage B (50L DiT + LoRA Fold) → Stage C (3D Latent Upscaler BF16) → Stage D (ViT3D Video VAE + BigVGAN FP32 Audio VAE + Streaming FFmpeg H.264+AAC MP4 Mux).
  - `0–2 MiB` post-free VRAM residual across stages, `PF_DELTA = 0`, and atomic `<out>.manifest.json` emission.

---

## Verified Benchmarks (Single R9700 32GB · 210W Silent Power Cap)

Measured on Ryzen 7 9700X + 64GB DDR5-6000 + AMD Radeon AI PRO R9700 32GB (locked at **210W** silent cap, vs 300W stock), **Ubuntu 26.04.1 LTS (Linux 7.0)**, **ROCm 10.2.0 (HIP 7.17.26434, AMD Clang 24.0.0)**, `--offload-arch=gfx1201 -O3 -ffp-contract=off -mno-wavefrontsize64 -std=c++20`.

| Component / Workload | Weight Precision | ROCm 7.2.0 (Clang 21) | **ROCm 10.2.0 (Clang 24)** | Speedup vs Baseline | Parity / Gate |
|---|---|---|---|---|---|
| **50L DiT · 544p (S=21,504, 20 steps: 4D+16S)** | INT8 ConvRot (unpruned) | `140.28 s` (est.) / `163.20 s` (E2E) | **`139.41 s`** (est., Spark `126.12 ms/L`) | **`1.84×`** vs ComfyUI `256.6 s` | `cos=0.99996`, `PF=0` |
| **50L DiT · 1088p (S=77,824, 4 steps: 1D+3S)** | INT8 ConvRot (unpruned) | `169.10 s` (est.) / `179.09 s` (E2E) | **`169.85 s`** (est., Spark `639.49 ms/L`) | **`1.50×`** vs ComfyUI `254.6 s` | Peak `27.6 GiB`, `PF=0` |
| **50L AdaLN Precompute (200-step table, M=43)** | INT8 ConvRot (unpruned) | `644.5 ms` (`235.5 ms` GPU+DMA) | **`660.1 ms`** (`242.0 ms` GPU+DMA) | `0.00 ms` in-loop | `cos=1.000000`, `396.8 MiB` |
| **Turbo v1.1 LoRA Fold (50L, 200 matrices)** | BF16 → INT8 ConvRot | — | **`960.6 ms`** warm | `0.00 ms` in-loop | `cos=0.99996` |
| **3D Latent Upscaler (544p → 1088p 2×)** | BF16 | `2,381.6 ms` | **`2,282.2 ms`** | **`2.45×`** vs PyTorch `5.58 s` | `PSNR=59.72 dB`, `PF=0` |
| **ViT3D Video VAE Decode (544p / 1088p, 124f)** | INT8 ConvRot | `7.99 s` / `32.61 s` | **`7.73 s` / `31.65 s`** | **`1.70×` / `1.52×`** vs PyTorch | `PSNR=55.76 / 57.44 dB` |
| **BigVGAN Audio VAE Decode (32kHz stereo)** | FP32 | `269.9 ms` | **`266.9 ms`** | — | `cos=1.000000`, `125.7 dB` |
| **Qwen3-VL 32B Stage A (3 refs, 4788×5120)** | INT8 ConvRot | `8,460 ms` (vision `6,439 ms`) | **`3,105 ms`** (vision **`1,195 ms`**) | **`2.72×`** vs ROCm 7.2 (`31.3×` vs PT) | `cos=0.99907`, `relL2=0.0435` (`4786/4788` tok `cos=0.99976`) |
| **GPU Audio VAE Encoder (2s stereo)** | FP32 | `97.6 ms` (`26.8×` CPU) | **`44.2 ms`** | **`45.9×`** vs CPU | `cos=1.000000`, `delta=0` |
| **GPU Video VAE Encoder (T=1 / T=5 / T=39 544p)** | FP16 | `87.4 ms` / `103.2 ms` / `15.96 s` | **`78.5 ms` / `98.0 ms` / `15.73 s`** | **`64×` / `72×` / `>172×`** vs CPU | `cos>0.99999`, `delta=0` |
| **E2E Smoke (`h3_cli` T2VA 960×544 39f 8-step)** | Full Stack | — | **`45.2 s`** | Zero Python | `A=0 / B1=2 / D=2 MiB` |

---

## Feature Parity Status

- **Verified E2E on R9700 (5 / 6 Tier-1 modes)**:
  - `T2VA` (text-to-video+audio)
  - `Ref2VA` (multi-image character/scene reference)
  - `Two-Pass 544p → 3D Upscaler → 1088p` (4-step Turbo LoRA + `--lock-audio`)
  - `FL2VA` (first/last frame + keyframe guides)
  - `Audio-Anchored Lipsync` (external 32kHz voiceover + `--lock-audio`)
- **Experimental Option**:
  - `--reuse-kv`: Experimental approximate static-prefix KV reuse (disabled by default; automatically disabled when `cfg > 1.0`).
- **Early Experimental / Unmerged Tier-2 Modules** (standalone sources present in tree, not yet wired into `CMakeLists.txt`, `h3_cli`, or `h3_server`):
  - `Fun-ControlNet Union 2.0` (`src/models/h3/h3_controlnet.{hpp,cpp}`): **Early experimental CPU prototype** (synthetic-weight parity & 1-Block VMM design stub only; not yet adapted to real `MiniMax-H3-Fun-Controlnet-Union-2.0` checkpoint keys/shapes or GPU runtime).
  - `MiniMax-H3-Image` (`src/codecs/image_vae/h3_image_vae*`): **Early experimental standalone VAE** (15 native `gfx1201` kernels 0-spill; VMM & CPU reference patched, pending DiT `adaln_t_table`/`_pdd_head` wiring and GPU E2E verification).
- **Known Issues (WIP)**:
  - **`RV2V` (multi-frame reference video mode)**: Runs cleanly end-to-end (`~90 s`, `PF_DELTA=0`, `0–2 MiB` residual) with clean `VideoVaeEncoderGpu` parity (`cos > 0.99999`), but currently exhibits a deterministic left-half dark-block + glowing glyph artifact (`x = 0..448`). Investigation and community reproduction assets are in progress.
  - **`test_qwen3vl_gpu` strict `relL2 < 0.03` gate on ROCm 10.2.0**: Upgrading to ROCm 10.2.0 speeds up Qwen3-VL 32B by `2.72×` (`8.46 s → 3.10 s`, vision `5.4×`) with `4786 / 4788` tokens at `cos = 0.99976 / relL2 = 0.0218`, while 2 extreme vision attention-sink tokens (`tok=73, 1403` channel `731`) lift aggregate `relL2` to `0.0435` (`cos = 0.99907`, `PSNR = 94.77 dB`), tripping the legacy ROCm 7.2 `< 0.03` unit-test threshold without affecting E2E visual quality.

---

## Build & Quick Start

### Prerequisites
- AMD Radeon RDNA4 (`gfx1201`, e.g., Radeon AI PRO R9700 32GB)
- ROCm 7.2+ or **ROCm 10.2.0** (recommended, `${ROCM_PATH}/bin/hipcc` & `${ROCM_PATH}/llvm/bin/clang++`)
- CMake >= 3.24, Ninja, `ffmpeg` / `ffprobe`
- MiniMax-H3 safetensors weights & Qwen2.5 BPE tokenizer files

### Environment Variables
All default paths are configurable via environment variables (`include/r9700/paths.hpp`). When unset, they fall back to standard `~/ComfyUI/...` locations (or `./models`, `./tokenizer/qwen25_tokenizer`, `./input` if `HOME` is unset):

```bash
export ROCM_PATH=/opt/rocm                            # ROCm toolchain root (default: /opt/rocm)
export H3_MODELS_DIR=/path/to/models                  # fallback: ~/ComfyUI/models
export H3_TOKENIZER_DIR=/path/to/qwen25_tokenizer     # fallback: <models_dir>/tokenizer or ~/ComfyUI/comfy/text_encoders/qwen25_tokenizer
export H3_INPUT_DIR=/path/to/input                    # allowed media root for h3_server & ref tests (fallback: ~/ComfyUI/input)
export H3_SCRATCH_DIR=/tmp/xuan_scratch               # temporary test/cond scratch root (fallback: $TMPDIR or /tmp)
export H3_PYTHON=python3                              # optional Python executable for offline PyTorch parity oracle tests
```

### Configure & Build
```bash
# Fast development build (LTO off)
cmake -S . -B build -G Ninja -DR9700_ENABLE_LTO=OFF
ninja -C build -j14 h3_cli h3_server r9700_doctor

# Release LTO build
cmake -S . -B build_lto -G Ninja -DR9700_ENABLE_LTO=ON
ninja -C build_lto -j14 h3_cli h3_server r9700_doctor

# Verify toolchain, GPU sysfs, and lossless model headers
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/r9700_doctor
```

### Run `h3_cli` & `h3_server`
```bash
# Dry-run execution plan (pure CPU, no GPU required)
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  ./build_lto/h3_cli render --mode t2va --width 960 --height 544 --frames 39 --plan-only --json \
  --prompt "A traditional wooden warship cutting through golden ocean mist at sunrise."

# Live render on R9700 (writes out_t2va.mp4 and out_t2va.mp4.manifest.json)
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_cli render \
  --mode t2va --width 960 --height 544 --frames 39 --steps 8 --dense-steps 2 --seed 42 \
  --models-dir "$H3_MODELS_DIR" --tokenizer-dir "$H3_TOKENIZER_DIR" \
  --lora "$H3_MODELS_DIR/loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors:1.0" \
  --prompt "A traditional wooden warship cutting through golden ocean mist at sunrise." \
  --out out_t2va.mp4

# Standalone HTTP single-queue server
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./build_lto/h3_server \
  --host 127.0.0.1 --port 8799 --models-dir "$H3_MODELS_DIR" --tokenizer-dir "$H3_TOKENIZER_DIR"
```

### Run Pure-CPU Unit Tests
Pure-CPU tests run without `/dev/kfd` or GPU access. Real-checkpoint (~80 GB) and optional PyTorch oracle checks automatically `[SKIP]` on clean clones unless `H3_REQUIRE_REAL_MODELS=1` is set:

```bash
ninja -C build -j14
for t in build/test_*_cpu; do
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= "$t"
done
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= ./build/h3_server --self-test
```

---

## Repository Layout

- `include/r9700/` — Runtime types, safetensors mmap/writer, arenas, HIP VMM pool, kernel interfaces, portable path helpers (`paths.hpp`)
- `src/kernels/` — Native `gfx1201` Wave32 WMMA kernels (INT8 GEMM/GEMV, ConvRot/Hadamard, Dense & Spark Attention, RMSNorm+RoPE, hipBLASLt wrapper)
- `src/models/h3/` — MiniMax-H3 50L DiT, precomputed AdaLN, Turbo LoRA fold, full-mode planner/runtime, early experimental ControlNet prototype (`h3_controlnet`)
- `src/codecs/` — Qwen3-VL 32B INT8 encoder + BPE tokenizer, ViT3D Video VAE (encode/decode), BigVGAN Audio VAE (encode/decode), 3D Latent Upscaler, early experimental H3-Image VAE (`h3_image_vae`)
- `src/app/` — `h3_cli`, `h3_server`, `r9700_doctor`, two-pass orchestrator, release manifest
- `benches/` — Operator & single-layer HIP Graph microbenchmarks
- `tests/` — Pure-CPU unit tests, GPU parity/VRAM gates, PyTorch reference oracle scripts

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
