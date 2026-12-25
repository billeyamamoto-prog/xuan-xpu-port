# Module Index — xpu-superbuild

Index of every xpu-* module integrated in the unified superbuild. Source = the
existing standalone `xpu-*` directory (not modified). Item = the Orca handoff
item number. Build = host / sycl / python. Needs B70 / weights / gold = whether
the module requires an Arc B70, public model weights, or ComfyUI/torch gold
outputs to run its tests.

All paths are relative to the bot root (`/home/node/.orca/bots/bot-2/`). No
private paths, keys, or personal data are embedded.

## Module table

| Module | Dir | Item | Purpose | C++ | Build | Test | B70 | Weights | Gold | Host-testable? |
|--------|-----|------|---------|-----|-------|------|-----|---------|------|----------------|
| VMM / staging allocator | `xpu-vmm-staging-allocator` | new | VMM/SVM memory arena + pinned staging allocator | 20 | host | host | no | no | no | **yes** |
| TE/VAE stage() runtime | `xpu-te-vae-stage-runtime` | 60 | stage() host runtime (sub-allocator + pinned staging + activation workspace) | 20 | host | host | no | no | no | **yes** |
| Video VAE encoder | `xpu-video-vae-encode` | 17 | video VAE encoder (encode_video_f32 / encode_fcn3d_direct_f32) | 17 | host,sycl | host,sycl | yes | yes | yes | host only off-B70 |
| Qwen3-VL TE | `xpu-qwen3vl-encoder` | 23 | Qwen3-VL text encoder (stage/encode) | 20 | host,sycl | host,sycl | yes | yes | yes | host only off-B70 |
| AddGuide/multiref | `xpu-addguide-multiref` | 25 | AddGuide / denoise mask / multi-reference input | 20 | host,python | host,python | no | no | yes | **yes** (host) |
| Ref2VA bf16 attention | `xpu-bf16-attn` | 26 | Ref2VA bf16 attention | 20 | host,sycl | host,sycl | yes | no | yes | host only off-B70 |
| Audio VAE + video VAE decoder | `xpu-av-vd` | 27 | audio VAE encode/decode + video VAE decoder | 17 | host,sycl | host,sycl | yes | yes | yes | host only off-B70 |
| Long-context | `xpu-longctx` | 30 | S>=149k long context / two-pass acceleration | 17 | host,sycl | host,sycl | yes | no | yes | host only off-B70 |
| Fusion kernels | `xpu-fusion` | 31 | fusion kernels / performance optimization | 17 | sycl | sycl | yes | no | yes | **no** (B70 only) |
| Pipeline skeleton | `xpu-pipeline` | 33 | standalone pipeline integration design + skeleton | 17 | host | host,orchestration | no | no | no | **yes** |
| Missing modules | `xpu-missing-modules` | 35 | tokenizer / sampler / muxer / weight conversion | 20 | host,python | host,python | no | no | no | **yes** (ffmpeg for mux) |
| LoRA/upscale | `xpu-lora-upscale` | 37 | LoRA / Turbo 4-step + Stage C latent upscale | 20 | host,sycl | host,sycl | yes | yes | yes | host only off-B70 |
| Conditioning | `xpu-conditioning` | 40 | exact-bf16 conditioning + GEMM rounding strategy | 20 | host | host | no | no | no | **yes** |
| Preprocess | `xpu-preprocess` | 42 | ref image/video/audio preprocessing + prompt tag/vision packaging | 20 | host,python | host,python | no | no | no | **yes** |
| Elementwise | `xpu-elementwise` | 44 | exact-bf16 elementwise + bit-exact GEMM accumulation | 20 | host | host | no | no | no | **yes** |
| Pipeline integration | `xpu-pipeline-integration` | 46 | host-side standalone pipeline integration + test | 20 | host,python | host,python,orchestration | no | no | no | **yes** (ffmpeg for mux) |
| Validation harness | `xpu-validation-harness` | 48 | unified build/validation harness + parity test scripts | 20 | python | python | no | no | no | **yes** |
| XMX kernels | `xpu-xmx-kernels` | 50 | XMX/oneDNN fast kernels for TE/VAE/attention perf | 20 | host,sycl | host,sycl | yes | no | no | host only off-B70 |
| LoRA/upscale SYCL kernels | `xpu-lora-upscale-sycl-kernels` | 52 | LoRA fold + Stage C SYCL device kernels | 20 | host,sycl | host,sycl | yes | no | no | host only off-B70 |
| Cond+elem SYCL kernels | `xpu-conditioning-elementwise-sycl-kernels` | 54 | conditioning + elementwise SYCL device kernels | 20 | host,sycl | host,sycl | yes | no | no | host only off-B70 |
| AddGuide/reinject SYCL kernels | `xpu-addguide-reinject-sycl-kernels` | 56 | AddGuide/denoise mask/reinject SYCL kernels | 20 | host,sycl | host,sycl | yes | no | no | host only off-B70 |
| ControlNet | `xpu-controlnet` | 58 | ControlNet / control hint support design + host prototype | 20 | host,python | host,python | no | no | yes | **yes** |
| ComfyUI gold probe | `xpu-comfyui-gold-probe` | new | ComfyUI MiniMax-H3 gold probe / parity scripts | python | python | python | no | yes | yes | parse-only off-B70 |
| Sparse attention | `xpu-sparse-attn` | 19 | Spark/Sol sparse attention | 20 | host,sycl | host,sycl | yes | no | yes | host only off-B70 |
| Standalone CLI runner | `xpu-cli-runner` | new | Standalone CLI / end-to-end runner (tokenizer→TE→preprocess/conditioning→sampler→DiT→VAE→mux) | 20 | host | host | no | no | no | **yes** (host stub mode) |
| MiniMaxAudioVAE DAC encoder | `xpu-audio-vae-encode` | new | Audio VAE encoder with bounded workspace (conv1d/AMPBlock/RVQ/AttnProjection), round-trips with xpu-av-vd decode | 20 | host;sycl | host | yes | yes | yes | host only off-B70 |
| DiT grounding / cross-attention | `xpu-cross-attn-grounding` | new | Cross-attention: Q from DiT hidden, K/V from VAE encode ref latent; KV sharing with self-attn | 20 | host;sycl | host | yes | no | yes | host only off-B70 |

**Host-testable** = can run its test suite on this host (no B70, no DPC++).
Modules marked "host only off-B70" compile on host but their SYCL device tests
require B70 + icpx. Modules marked "no" (fusion) are SYCL-only and cannot run
host tests at all.

## Per-module API surface (summary)

- `xpu_vmm_staging_allocator` — `VmmArena`, `PinnedStaging`, `StageVmmScopeGuard`, `MemoryBudgetTracker`, `VmmStagingAllocator`, `check_memory_budget()`
- `xpu_te_vae_stage_runtime` — `stage_qwen3vl_encoder`, `stage_video_vae_encoder`, `stage_audio_vae`, `stage_video_vae_decoder`, `StageContext`, `PinnedStaging`
- `xpu_video_vae_encode` — `VideoVaeEncoderXpu::stage/encode_video_f32/encode_fcn3d_direct_f32`, `EncoderSchema`
- `xpu_qwen3vl_encoder` — `Qwen3VLEncoderXpu::stage/encode`, `Qwen3VLConfig`, `RuntimeBuffers`
- `xpu_av_vd` — `AudioVaeXpu::stage/decode`, `VideoVaeDecoderXpu::stage/decode_chunk`, configs + weight views
- `xpu_addguide_multiref` — `xpu_addguide` namespace (packed layout, cond rows)
- `xpu_bf16_attn` — `xpu_bf16_attn` namespace (bf16 attention)
- `xpu_longctx` — `xpu_longctx` namespace (Q-chunked flash attention)
- `xpu_fusion` — `xpu_fusion` namespace (fused MLP SwiGLU)
- `xpu_pipeline` — `xpu_pipeline::Pipeline`, module interfaces (`ITextEncoder`, `IVideoVae`, `IAudioVae`, `IDiT`, `IAttention`, `IFusion`, `ISampler`, `IMux`)
- `xpu_missing_modules` — `xpu_missing` namespace (tokenizer/sampler/muxer/weight_converter)
- `xpu_lora_upscale` — `xpu_lora_upscale` namespace (LoRA fold, upscaler_3d)
- `xpu_conditioning` — `xpu_conditioning` namespace (conditioning_xpu, bf16_compat)
- `xpu_preprocess` — `xpu_preprocess` namespace (preprocess_xpu)
- `xpu_elementwise` — `xpu_elementwise` namespace (elementwise_xpu, bf16_rne)
- `xpu_pipeline_integration` — `xpu_pipeline_integration` namespace (pipeline_integration)
- `xpu_xmx_kernels` — `xpu_xmx` namespace (XMX GEMM/ConvRot, oneDNN conv)
- `xpu_lora_upscale_sycl_kernels` — `xpu_lora_fold_kernels`, `xpu_upscaler_3d_kernels`
- `xpu_conditioning_elementwise_sycl_kernels` — `xpu_conditioning_kernels`, `xpu_elementwise_kernels`
- `xpu_addguide_reinject_sycl_kernels` — `xpu_addguide_reinject_kernels` (reinject kernels)
- `xpu_controlnet` — `xpu_controlnet` namespace (controlnet_kernels)
- `xpu_validation_harness` — `python/harness_core.py`, `python/parity_check.py`
- `xpu_comfyui_gold_probe` — `python/gold_probe.py`, `python/parity_export.py`, `python/probe_compat.py`
- `xpu_sparse_attn` — `xpu_sparse_attn` namespace (sparse attention)
- `xpu_cli_runner` — `xpu_cli_runner` namespace (CLIConfig, CLIRunner, run_cli_main); wraps xpu-pipeline-integration (item 46) with CLI arg parsing, per-stage timing, VRAM estimation, timeout, and resource cleanup
- `xpu_audio_vae_encode` — `xpu_audio_vae_encode` namespace (AudioVaeEncoderXpu, encode_workspace_bounds, check_workspace_bounds); MiniMaxAudioVAE DAC encoder with bounded workspace
- `xpu_cross_attn_grounding` — `xpu_cross_attn_grounding` namespace (CrossAttnGroundingXpu, CrossAttnConfig, cross_attend, cache_kv_for_self_attn); DiT grounding / cross-attention: Q from DiT hidden, K/V from VAE encode ref latent, KV sharing with self-attn

## Duplicate / conflicting headers (resolved by target-scoped include paths)

| Header | Modules that carry it | Resolution |
|--------|----------------------|------------|
| `sycl_compat.hpp` | addguide-reinject-sycl-kernels, conditioning, conditioning-elementwise-sycl-kernels, controlnet, elementwise, lora-upscale-sycl-kernels, pipeline-integration, te-vae-stage-runtime, vmm-staging-allocator | Each module's `include/` is target-scoped; no global include path, so no collision. Canonical shared copy at `xpu-superbuild/common/sycl_compat.hpp`. |
| `bf16_rne.hpp` | addguide-reinject-sycl-kernels, conditioning-elementwise-sycl-kernels, controlnet, elementwise, lora-upscale-sycl-kernels | Same — target-scoped per module. |
| `xpu_common.hpp` | addguide-reinject-sycl-kernels, conditioning-elementwise-sycl-kernels, lora-upscale-sycl-kernels | Same — target-scoped per module. |
| `sycl_kernels.hpp` | av-vd, qwen3vl-encoder, video-vae-encode | Same — target-scoped per module (each in its own `src/`). |
| `bf16_compat.hpp` | conditioning | Only one module carries it. |

No namespace conflicts: every module uses its own `xpu_<name>` namespace; only
`sycl` is shared (standard namespace, forward-declaration / inline functions,
ODR-safe).

## Modules that can ONLY run on B70 (SYCL device tests)

- `xpu-fusion` — SYCL-only (`build: [sycl]`, `test: [sycl]`). Cannot run host tests.

All other modules have a host C++20 or Python path that runs off-B70.

## P1-P3 Integration Status (completed)

| Priority | Task | Status | Details |
|----------|------|--------|---------|
| P1 | Wire `VmmStagingAllocator` into `stage_runtime` (item 60) and `pipeline`/`pipeline_integration` (items 33/45) `prepare()`/`stage()` | **Done** | `stage_runtime.cpp` now builds each module's weights/activations via `VmmStagingAllocator` (arena sub-alloc + pinned-staging H2D + budget tracker). `xpu_pipeline.cpp::prepare()` allocates ONE device buffer sized by `sum(plan_device_bytes()) + 256 MiB headroom`, checks `< 29 GiB` via `check_memory_budget()`, sub-allocates contiguous regions through `VmmStagingAllocator::alloc_arena()`, and passes each region to module `stage()`. `Pipeline::bind_queue()` binds the SYCL queue for `sycl::malloc_device`; `release()` frees the single buffer. StageVmmScopeGuard available for stage-scratch release. |
| P2 | Add `CMakeLists.txt` to 4 modules missing one (qwen3vl-encoder, sparse-attn, bf16-attn, addguide-multiref) | **Done** | Each module now has its own `CMakeLists.txt` (host library + optional SYCL target), is `HAS_CMAKE=TRUE` in `module_config.cmake`, and is added via `add_subdirectory()` in the superbuild. `<sycl/sycl.hpp>` is mapped to `xpu-superbuild/common/sycl/sycl.hpp` stub for host builds. |
| P3 | Wire real modules into `xpu-pipeline` via `XPU_PIPELINE_USE_REAL_MODULES=ON` | **Done** | `xpu-pipeline/CMakeLists.txt` iterates `XPU_REAL_MODULES`, `add_subdirectory()`s each real module's `CMakeLists.txt`, and links their `xpu_<module>_host` targets. P3 adapters (`HostTextEncoderAdapter`/`HostAudioVaeAdapter`/`HostVideoVaeAdapter`) in `xpu-pipeline-integration/include/host_modules.hpp` wrap real module prototypes, bind a `sycl::queue` via `bind_queue()`, handle API signature differences (stage adds `queue&`, `open_and_probe`/`load` name differences, `EncodeResult` bf16→f32 conversion), and allocate the Audio VAE decode workspace via `VmmStagingAllocator` arena sub-allocation. `HostVideoVaeAdapter::stage/encode` call the real module; `decode` is encoder-only (needs separate VideoVaeDecoderXpu). Stubs remain the default fallback (`OFF`); device-only modules stay stubs on host. |
| P3.5 | XMX/oneDNN fast-path integration into bf16-attn / longctx / fusion | **Done** | Each of `xpu-bf16-attn`, `xpu-longctx`, `xpu-fusion` now has optional XMX fast path gated by `-DXPU_USE_XMX_KERNELS=ON` and `cfg.use_xmx=true`. Scalar SYCL remains the default fallback. `xpu-bf16-attn`: attention → `XmxKernels::attention_bf16` (bf16 output only). `xpu-longctx`: dense attention → `XmxKernels::attention_bf16` (sliding_window/prefix mismatch falls back). `xpu-fusion`: gate/up GEMM → `gemm_int8_bf16_out` (int8 act × int8 weight), down_proj GEMM → `gemm_convrot_int8_bf16_out` (bf16 SwiGLU act), RMSNorm → `rmsnorm_rope_inplace`. Each module's CMakeLists conditionally adds xpu-xmx-kernels include dir + source when `XPU_USE_XMX_KERNELS=ON`. |

## Build order / integration dependencies

Dependency-aware order (the superbuild respects this via `XPU_SUPERBUILD_MODULES`):

1. `xpu-vmm-staging-allocator` — foundation (arena + pinned staging). No deps.
2. `xpu-te-vae-stage-runtime` — stage() runtime using `VmmStagingAllocator`. Builds on (1).
3. `xpu-video-vae-encode`, `xpu-av-vd`, `xpu-qwen3vl-encoder` — leaf encoders/decoders.
4. `xpu-pipeline` — orchestrator; `prepare()` now does real VMM buffer allocation + sub-allocation (P1).
5. `xpu-pipeline-integration` — end-to-end host integration test.
6. Everything else — independent leaf modules.

## Integration with xpu-validation-harness

`xpu-validation-harness` (item 48) is the unified build/validation harness. It
discovers `xpu-*` directories under the bot root and builds/tests each. The
superbuild does not replace it — they complement:

- Superbuild = one-key CMake build of all modules (host + B70).
- Harness = per-module build/test/parity matrix with skip logic (no compiler,
  no B70, no weights, no gold → skip, never crash).

Run the harness against the superbuild root:
```bash
cd /home/node/.orca/bots/bot-2/xpu-validation-harness
python3 python/harness_core.py --root /home/node/.orca/bots/bot-2 --modules xpu-elementwise,xpu-conditioning --build host --test host
```

## Next-step integration priority

1. **P1–P3.5** — **Completed** (see status table above).
2. **P4** — Run `xpu-validation-harness` parity checks against ComfyUI gold on B70 for all `needs_gold` modules.
3. **P5** — On B70, build SYCL targets (`./build_all.sh b70`) and run device tests for modules with real SYCL kernels (elementwise, conditioning, XMX, attention, fusion, ...). Verify XMX fast-path relL2 and speedup.

## Attribution

Original code, Apache-2.0, derivative of xuan's standalone modules
(https://github.com/yixuzang01-design/xuan). Public information only; no
ComfyUI code copied; no private files/keys/personal data.
