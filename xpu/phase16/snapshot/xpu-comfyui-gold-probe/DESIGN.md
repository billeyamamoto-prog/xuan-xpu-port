# DESIGN — ComfyUI MiniMax-H3 Gold Probe / Parity Scripts

xuan-XPU verification tooling: capture intermediate activations from ComfyUI's
public MiniMax-H3 modules/nodes (Qwen3-VL TE, video/audio VAE, DiT, sampler,
AddGuide/Ref2VA) via PyTorch forward hooks, export them to npz/json (optionally
safetensors), and compare vs XPU module outputs with relL2 / max abs diff /
shape / dtype / NaN checks. Compatible with xpu-validation-harness
`python/parity_check.py`.

## Scope

- **Input**: prompt text, reference images/frames, resolution, frame count, seed.
- **Captured (via forward hooks, no vendor modification)**:
  - Qwen3-VL TE: embeddings, per-layer hidden states, norms, q/k/v/o projections,
    MLP activations, text_embeds output.
  - Conditioning: condition_proj, token_refiner, patch_embed, AdaLN tables.
  - Video VAE: conv_in, per-level norm/conv, quant_conv, post_quant_conv,
    x_embedder, transformer blocks, proj_out, latent output.
  - Audio VAE: dec_in_proj, conv_pre, upsample conv_transpose1d, resblocks,
    up/down filters, waveform output.
  - DiT: transformer blocks, attention q/k/v/out, AdaLN, final layer.
  - Sampler: sigmas, intermediate latent per step.
  - AddGuide/Ref2VA: packed layout, cond rows, control hint / mask reinject.
- **Output**: per-module `.npz` + `captured_activations.npz` +
  `probe_summary.json`; optionally `.safetensors`.
- **Parity**: `parity_export.py` loads captured + gold `.npz`/`.npy`/`.bin`,
  computes relL2 / max abs diff, shape/dtype/NaN checks, emits JSON in the
  same schema as `parity_check.py` (module, status, relL2, max_abs_diff,
  budget_relL2, budget_max_diff, detail).

## Architecture

```
xpu-comfyui-gold-probe/
├── python/
│   ├── probe_compat.py     # safe imports (torch/comfy/safetensors/numpy/PIL);
│   │                        # skips gracefully if any is missing
│   ├── gold_probe.py       # main probe: loads ComfyUI models, registers
│   │                        # forward hooks, runs forward pass, exports npz/json
│   ├── parity_export.py    # captures vs gold: relL2/maxdiff/shape/dtype/NaN
│   └── fixtures/
│       ├── synthetic_prompt.txt
│       └── synthetic_model_spec.json
├── DESIGN.md               # this file
├── README.md               # how to run on B70 / owner venv
├── BUILD.md                # build (Python, none) + CMakeLists for harness
├── BENCHMARK.md            # benchmark plan
└── CMakeLists.txt          # harness discovery (python build/test)
```

### probe_compat.py

Guards every optional import:
- `torch`, `numpy`, `safetensors`, `PIL` — hard-optional; `HAS_*` flags.
- `comfy` and submodules (`sd`, `model_management`, `samplers`, `text_encoders`,
  `vae`) — loaded lazily; ComfyUI root resolved from `H3_COMFY_ROOT` env or
  `~/ComfyUI`, inserted into `sys.path` only if present.
- Helpers: `to_numpy`, `tensor_shape`, `tensor_dtype`, `is_finite`, `has_nan_inf`,
  `load_safetensors_tensors`, `save_safetensors`, `save_npz`, `load_npz`,
  `save_json`, `load_json`, `capability_summary`.

Never raises on missing dependency; every function returns None / False / empty
instead of crashing.

### gold_probe.py

`ProbeConfig` — prompt (inline or file), refs, frames, resolution, seed, output
dir, module list, model paths (clip/video_vae/audio_vae/dit), export flags.

`run_probe(cfg)`:
1. Capability pre-check (torch, numpy, comfy) → SKIP with reason if missing.
2. Load each model via guarded loaders (`load_clip_minimax`, `load_vae`,
   `load_checkpoint`) → each loads independently; failure on one does not
   abort the others. Error recorded in `probe_summary.json`.
3. Register forward hooks on discovered submodules (attribute-path discovery,
   bounded recursion depth, `id()` dedup) → `Captured` store.
4. Run forward pass (`clip.tokenize` + `encode_from_tokens_scheduled`) if prompt
   given → capture `text_embeds`.
5. Export: per-module `.npz`, combined `captured_activations.npz`,
   `probe_summary.json`, optional `.safetensors`.
6. Returns `{status, detail, capabilities, hooked, captured_summary, outputs}`.

Hook registration is best-effort: `_find_attr` tries a list of dotted attribute
paths; `_register_hooks_on_module` recurses with `max_depth=4`; each hook stores
shape/dtype/finite/NaN-Inf plus hook time.

### parity_export.py

`parity_check_module(captured_dir, gold_dir, module, budget_relL2,
budget_maxdiff)`:
1. Find captured `.npz` for the module (prefers `module_captured.npz`, falls
   back to `captured_activations.npz`).
2. Find gold `.npz`/`.npy`/`.bin`/`.gold` for the module.
3. Shape/dtype/NaN checks; relL2 / max abs diff vs budgets.
4. Emits JSON: `{module, status, relL2, max_abs_diff, budget_relL2,
   budget_max_diff, detail, ...}` — same schema as
   `xpu-validation-harness/python/parity_check.py`.

SKIP (never crash) if: numpy missing, no captured npz, no gold file, load
failure.

## Vendor quirks handled / documented

- **Unary minus**: some ComfyUI Minimax nodes apply `-latent` or `-sigma`
  internally; probe captures post-hook tensors as-is so the sign convention is
  preserved for comparison.
- **Conv3d autopad**: ComfyUI/pytorch Conv3d with `padding="same"` (autopad)
  may pad differently than the XPU oneDNN path; document in README that spatial
  dims should be compared after center-cropping to the smaller shape.
- **bf16 vs f32 storage**: Qwen3-VL TE stores bf16; probe converts to f32
  numpy for comparison; relL2 budget accounts for bf16 rounding.
- **INT8 ConvRot weights**: probe does not quantize/dequantize; it captures
  activations only. Weight quantization equivalence is checked separately
  (item 40/44).

## Skip / fallback rules (never crash)

| Condition | Action |
|-----------|--------|
| torch / numpy missing | SKIP, detail = dependency missing |
| ComfyUI not importable | SKIP, detail = set H3_COMFY_ROOT |
| clip model path missing | SKIP that module, continue others |
| VAE / DiT path missing | SKIP that module, continue others |
| attribute path not found on module | skip hook, continue |
| hook registration fails | skip hook, continue |
| forward pass fails | capture what was hooked, report error in detail |
| gold file missing | parity → SKIP |

## Deliverables

1. `DESIGN.md` (this file)
2. `README.md` — run instructions on B70 / owner venv
3. `BUILD.md` — Python build (none) + CMakeLists for harness discovery
4. `BENCHMARK.md` — benchmark / acceptance plan
5. `CMakeLists.txt` — harness module registration
6. `python/probe_compat.py` — safe import shims
7. `python/gold_probe.py` — main probe
8. `python/parity_export.py` — capture vs gold comparison
9. `python/fixtures/synthetic_prompt.txt` — synthetic prompt
10. `python/fixtures/synthetic_model_spec.json` — synthetic model spec
