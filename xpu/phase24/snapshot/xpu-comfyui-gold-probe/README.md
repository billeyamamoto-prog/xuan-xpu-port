# xpu-comfyui-gold-probe — ComfyUI MiniMax-H3 Gold Probe / Parity Scripts

Capture intermediate activations from ComfyUI's public MiniMax-H3 modules/nodes
(Qwen3-VL TE, video/audio VAE, DiT, sampler, AddGuide/Ref2VA) via PyTorch
forward hooks, export to npz/json (optionally safetensors), and compare vs XPU
module outputs with relL2 / max abs diff / shape / dtype / NaN checks.

Compatible with `xpu-validation-harness/python/parity_check.py` (npz → .npy).

## Prerequisites (B70 / owner venv)

- Python 3.11+
- `torch` (CPU or CUDA/ROCm; GPU only needed for the forward pass)
- `numpy`
- `safetensors` (optional, for .safetensors export)
- `Pillow` (optional, for reference image loading)
- ComfyUI installed at `~/ComfyUI` or `$H3_COMFY_ROOT` (the MiniMax-H3
  custom nodes / models must already be present — this tool does not install
  them)
- Public model weights (your own): Qwen3-VL CLIP safetensors, video VAE,
  audio VAE, DiT checkpoint

No DPC++ / B70 / compiler needed to author or run the host portions. The probe
itself runs on CPU or GPU depending on torch and ComfyUI configuration.

## File layout

```
xpu-comfyui-gold-probe/
├── DESIGN.md
├── README.md          # this file
├── BUILD.md
├── BENCHMARK.md
├── CMakeLists.txt
├── python/
│   ├── probe_compat.py     # safe import shims (never crashes on missing dep)
│   ├── gold_probe.py       # main probe (forward hooks, export npz/json)
│   ├── parity_export.py    # captures vs gold: relL2/maxdiff/shape/dtype/NaN
│   └── fixtures/
│       ├── synthetic_prompt.txt
│       └── synthetic_model_spec.json
```

## 1. Run the gold probe (capture activations)

```bash
cd /home/node/.orca/bots/bot-2/xpu-comfyui-gold-probe

# Minimal run (synthetic prompt, no ComfyUI models → skips gracefully):
python3 python/gold_probe.py \
    --prompt-file python/fixtures/synthetic_prompt.txt \
    --out build/gold_probe_out

# Full run on B70 (with ComfyUI + public weights):
export H3_COMFY_ROOT=~/ComfyUI
export H3_MODELS_DIR=~/ComfyUI/models

python3 python/gold_probe.py \
    --prompt-file python/fixtures/synthetic_prompt.txt \
    --refs ~/ComfyUI/input/ref1.png ~/ComfyUI/input/ref2.png \
    --frames 17 --resolution 544 --seed 20261215 \
    --out build/gold_probe_out \
    --modules qwen3vl_te,conditioning,video_vae,audio_vae,dit,sampler,addguide_ref2va \
    --clip-model $H3_MODELS_DIR/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
    --video-vae $H3_MODELS_DIR/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae $H3_MODELS_DIR/vae/minimax_h3_audio_vae_fp32.safetensors \
    --dit-model $H3_MODELS_DIR/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors \
    --save-safetensors
```

Outputs (in `--out`):
- `captured_activations.npz` — all captured activations (numpy arrays)
- `<module>_captured.npz` — per-module activations (one per probed module)
- `probe_summary.json` — capabilities, hooked modules, captured summary, errors
- `captured_activations.safetensors` (only with `--save-safetensors`)

## 2. Run parity vs ComfyUI gold

```bash
python3 python/parity_export.py \
    --captured build/gold_probe_out \
    --gold build/comfyui_gold \
    --module qwen3vl_te \
    --out build/parity_qwen3vl_te.json \
    --budget-relL2 3.0e-3 --budget-maxdiff 2.0e-3
```

The gold dir should contain `<module>.npz` / `.npy` / `.bin` / `.gold` files
produced by the ComfyUI reference (torch) run on B70.

Exit code: 0 = PASS, 1 = FAIL/SKIP/ERROR. The JSON report matches the schema of
`xpu-validation-harness/python/parity_check.py`.

## 3. Integrate with xpu-validation-harness

Add to `xpu-validation-harness/config/modules.yaml`:

```yaml
  - name: xpu-comfyui-gold-probe
    description: "ComfyUI MiniMax-H3 gold probe / parity scripts"
    build: [python]
    test: [python]
    needs_weights: true
    needs_gold: true
    needs_b70: false
    needs_ffmpeg: false
    skip_if: [no_gold]
```

Then run:
```bash
cd /home/node/.orca/bots/bot-2/xpu-validation-harness
python3 python/harness_core.py --modules xpu-comfyui-gold-probe --build python --test python \
    --weights $H3_MODELS_DIR --gold $GOLD_DIR
```

The harness skips if ComfyUI/torch/gold are unavailable (never crashes).

## Known vendor quirks & fallback

| Quirk | Handling |
|-------|----------|
| Unary minus (`-latent`, `-sigma`) in ComfyUI Minimax nodes | Probe captures post-hook tensors as-is; sign convention preserved for comparison. |
| Conv3d autopad (`padding="same"`) | Spatial dims may differ from oneDNN path; compare after center-cropping to the smaller shape. |
| bf16 storage (Qwen3-VL TE) | Probe converts to f32 numpy; relL2 budget accounts for bf16 rounding (use ≤ 1e-2 for TE). |
| INT8 ConvRot weights | Probe captures activations only (no quantize/dequantize). Weight equivalence checked separately (item 40/44). |
| Missing ComfyUI / torch / GPU | Probe SKIPs with a reason; never crashes. |

## Memory / time notes

- Qwen3-VL 32B INT8: ~15–25 GB VRAM on B70; unload each encoder after capturing
  to avoid OOM (see `comfy.model_management.unload_all_models()`).
- Full DiT forward at 544p: tens of seconds per step; limit `--frames` and
  `--resolution` for smoke tests.
- Captured activations can be large (per-layer hidden states); use `--modules`
  to restrict to the modules under test.

## Attribution

Original code, Apache-2.0. Public information only; hooks into public ComfyUI
MiniMax-H3 modules/nodes without modifying vendor code. No private paths, keys,
or personal data embedded.
