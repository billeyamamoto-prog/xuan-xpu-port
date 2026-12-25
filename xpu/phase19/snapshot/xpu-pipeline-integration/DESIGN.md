# DESIGN — xuan-XPU Host-Side Standalone Pipeline Integration + Test

Integrates all previously delivered host-only xuan-XPU modules into the standalone
pipeline skeleton (`xpu-pipeline/`, item 33) and provides a compilable host-only
integration program (`configure → prepare → run → release`) with tests/fixtures.

Modules integrated (all host C++20 / Python, no GPU needed for host build):
| Item | Module | Delivered as | Role in pipeline |
|------|--------|--------------|------------------|
| 17 | video VAE encode | xpu-video-vae-encode.tar.gz | IVideoVae encode/decode |
| 23 | Qwen3-VL text encoder | xpu-qwen3vl-encoder.tar.gz | ITextEncoder |
| 25 | AddGuide / denoise mask / multiref | xpu-addguide-multiref.tar.gz | Conditioning packing + packed layout |
| 26 | Ref2VA bf16 attention | xpu-bf16-attn.tar.gz | IAttention |
| 27 | audio VAE + video VAE decoder | xpu-av-vd.tar.gz | IAudioVae, IVideoVae decode |
| 30 | Long-context two-pass | xpu-longctx.tar.gz | Stage B1→C→B2→D |
| 31 | Fusion kernels | xpu-fusion.tar.gz | IFusion (MLP SwiGLU) |
| 33 | Pipeline skeleton | xpu-pipeline.tar.gz | xpu_pipeline orchestrator + abstract interfaces |
| 35 | Tokenizer / sampler / mux / weight conversion | xpu-missing-modules.tar.gz | ITokenizer, ISampler, IMux, weight conversion |
| 37 | LoRA / Turbo 4-step + Stage C upscaler | xpu-lora-upscale.tar.gz | Stage C 3D upscale |
| 40 | Exact-bf16 conditioning | xpu-conditioning.tar.gz | condition_proj, token refiner, patch embed, AdaLN, RMSNorm+mod, qk-norm+RoPE |
| 42 | Ref media preprocess + prompt tag | xpu-preprocess.tar.gz | ref image/video/audio preprocess, prompt tags, vision blocks, packed layout |
| 44 | Exact-bf16 elementwise + GEMM | xpu-elementwise.tar.gz | RMSNorm, RoPE, SwiGLU, residual, bit-exact GEMM |

This item (46): host-only integration program that wires items 35/40/42/44 into the
item 33 skeleton interfaces, plus tests/fixtures with synthetic data.

Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
and src/models/h3/ design. Public information only.

PROTOTYPE: pure host C++20 + Python 3, compiles/runs standalone (no DPC++, no B70,
no GPU). SYCL device bodies live in per-module prototypes; host stubs mark where
B70/SYCL implementation is required.

Safety rules: kernels see device pointers only (stubs treat device pointers as
host-accessible for validation); weights copied once via pinned staging; single
kernel ≤ 98,304 work-items; no weight overcommit; existing `xpu/` paths untouched;
ComfyUI/torch fallback preserved (gated by `allow_fallback`).

---

## 1. Integration Architecture

The pipeline (`xpu_pipeline::Pipeline`) holds abstract module interfaces
(`module_interfaces.hpp`) and orchestrates Stage A → B1 → C → B2 → D. This item
provides **host-only implementations** of every interface:

```
Pipeline::configure()  →  validate config, store module impls
Pipeline::prepare()    →  probe (host mmap, 0 GPU), plan VRAM, stage weights once
Pipeline::run()        →  tokenize → TE encode → sampler schedule → DiT steps
                          → (two-pass: Stage C upscale → B2 refine)
                          → VAE decode → mux → MP4
Pipeline::release()    →  release all modules
```

Data flow (host-only validation build):
1. **Tokenizer** (item 35 Qwen BPE): prompt → token ids [S]
2. **Preprocess** (item 42): ref media resize/sampling, prompt tags → packed layout
   (position_ids [S,3], segments [n,4], img/audio update flags)
3. **Conditioning** (item 40): token ids → text embed via condition_proj + token
   refiner; ref video/audio → patch embed; AdaLN tables from timestep
4. **Elementwise** (item 44): RMSNorm, RoPE, SwiGLU, residual, bit-exact GEMM used
   inside conditioning + DiT block stubs
5. **TE** (item 23): text encode [S] → hidden [S, hidden] (bf16 device)
6. **DiT** (item 33 skeleton + item 26/31): forward_step per sampling step
7. **Sampler** (item 35): sigma schedule + Euler dual-clock update
8. **VAE** (items 17/27): encode pixels→latent (Stage A ref), decode latent→pixels (Stage D)
9. **Mux** (item 35): pixels + PCM → MP4

---

## 2. Host Module Implementations (this item)

### 2.1 HostTokenizer (implements ITokenizer)
Wraps item 35 `xpu_missing::QwenTokenizer`. Implements `load()`/`encode()`/`vocab_size()`.
- `encode()` maps plain text → token ids [S] int32.
- Needs public `vocab.json` + `merges.txt` (no private data).
- **Host-only**: compiles with g++; no SYCL.

### 2.2 HostSampler (implements ISampler)
Wraps item 35 `xpu_missing::SamplerScheduler`. Implements `build_schedule()` +
`euler_step()`. Dual-clock: video sigma_v / audio sigma_a shift independently.
- `build_schedule()` → sigmas_v, sigmas_a (matches pipeline `ISampler` signature).
- `euler_step()` → x_next = x + (sigma_next - sigma) * v_pred, audio locked when
  `lock_audio=true`.
- **Host-only**: pure CPU f32.

### 2.3 HostMux (implements IMux)
Wraps item 35 `xpu_missing::Muxer`. Implements `mux(Pixels, AudioLatent, path)`.
- Converts `Pixels` f32 [0,1] → rawvideo pipe to ffmpeg; audio PCM → f32le pipe.
- ffmpeg subprocess via pipe2/fork/execv (zero popen/system).
- **Host-only**: needs system ffmpeg binary at runtime (not at compile).

### 2.4 HostTextEncoder / HostVideoVae / HostAudioVae / HostDiT / HostAttention / HostFusion
These wrap items 23/17/27/26/31 where available, otherwise are **stubs** that
return "needs B70/SYCL implementation" errors. They exercise the orchestration
flow (configure/prepare/run/release) without a GPU.

### 2.5 ConditioningIntegrator (item 40 + 42 + 44)
Wires preprocess packed layout + conditioning module + elementwise ops together
to produce the conditioning inputs (text embed, cond video/audio latents, segment
descs) that `DiT::forward_step()` consumes. This is the core new integration code.

---

## 3. Interface / Data-Type Mapping

| Pipeline concept | Pipeline type | Delivered module | Shape/dtype | Layout |
|------------------|---------------|------------------|-------------|--------|
| token ids | std::vector<int32_t> | item 35 tokenizer | [S] int32 | row-major |
| packed layout position_ids | std::vector<double> | item 42 preprocess | [S,3] f64 | row-major |
| segments | std::vector<int32_t> flat | item 42 preprocess | [n,4] int32 | {start,stop,kind,sub} |
| text embed | float* device | item 23 TE / item 40 conditioning | [B,Ltxt,hidden] bf16 | device |
| cond video/audio latent | float* device | item 17/27 VAE + item 40 patch embed | [B,24,T,H/16,W/16] / [B,32,2,Ta] f32 | device |
| DiT hidden | float* device | item 33 skeleton | [S,hidden] bf16 | device |
| velocity | float* device | item 33 skeleton | [S,hidden] bf16 | device |
| video pixels | Pixels f32 [0,1] | item 17/27 VAE decode | [B,3,T,H,W] f32 | host/device |
| audio PCM | f32 [-1,1] | item 27 VAE decode | [B,2,N] f32 | host/device |

Error handling: every module method returns `bool` + `std::string*` error. Pipeline
aborts on first failure; `allow_fallback` gates ComfyUI/torch fallback (not
implemented in host build; returns clear error).

---

## 4. What Needs B70 / SYCL (not implemented here)

| Module | Interface method | Needs on B70 |
|--------|------------------|--------------|
| ITextEncoder::encode | real SYCL TE kernels | item 23 prototype |
| IVideoVae::encode/decode | real SYCL VAE kernels | items 17/27 |
| IAudioVae::encode/decode | real SYCL VAE kernels | item 27 |
| IDiT::forward_step | real SYCL DiT block + attention + fusion | items 26/31 + DiT |
| IAttention::forward | real SYCL flash attention | item 26 |
| IFusion::fused_mlp_swiglu | real SYCL fusion kernel | item 31 |
| Weight conversion | offline tool (safetensors → tiled INT8) | item 35 tool |

Host stubs are provided so the pipeline skeleton links and the orchestration flow
(ex configure → prepare → run → release) can be validated on any C++20 host.

---

## 5. Test Plan

Host unit tests (compile/run anywhere, no B70):

1. **Tokenizer**: load public vocab.json/merges.txt, encode sample prompt,
   verify token ids count and special tokens.
2. **Sampler**: build_schedule produces sigmas_v/sigmas_a of length steps+1;
   euler_step updates latent by (sigma_next - sigma) * v_pred; audio locked when
   lock_audio=true.
3. **Preprocess + packed layout**: ref image resize / video sampling / audio pad;
   build_packed_layout produces position_ids [S,3] + segments with correct
   kind codes (0=Text,1=CondVideo,2=RefAudio,3=Audio,4=Video) and img/audio
   update flags (0=cond,1=target).
4. **Conditioning + elementwise**: RMSNorm / RoPE / SwiGLU / residual / GEMM
   (from item 44) vs f32 reference within relL2 budgets.
5. **Integration end-to-end**: configure → prepare → run → release with synthetic
   model spec; verify all stages executed, no crash, result fields populated.

B70 tests (when ported): each SYCL kernel ≤ 98,304 work-items; device pointers
only; single weight copy; no overcommit; end-to-end two-pass 1088p vs ComfyUI
gold relL2 ≤ 3e-3.

---

## 6. Deliverables

1. `DESIGN.md` (this file)
2. `include/pipeline_integration.hpp` — integration program header
3. `include/host_modules.hpp` — host module interface implementations
4. `src/pipeline_integration_main.cpp` — configure/prepare/run/release driver
5. `src/host_modules.cpp` — host module implementations
6. `tests/test_integration.cpp` — integration test driver
7. `fixtures/synthetic_model_spec.hpp` — synthetic model spec for tests
8. `python/run_pipeline_test.py` — Python test driver
9. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`
