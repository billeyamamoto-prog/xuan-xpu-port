# Benchmark / verification plan — host-side pipeline integration

## Host unit tests (compile/run anywhere, no B70)

```bash
./xpu_pipeline_integration_test
```

| Test | What it checks |
|------|----------------|
| tokenizer | load synthetic vocab.json/merges.txt; encode prompt → token ids; vocab_size; is_loaded |
| sampler | build_schedule → sigmas_v/sigmas_a length steps+1, decreasing; euler_step → x + (σ_next−σ)·v_pred; lock_audio leaves audio unchanged |
| preprocess + packed layout | ref image resize (Match, ×32 align, never upscale); ref video sampling (17k+5, latent_t); audio pad/trim; prompt tag parse/validate; packed layout segments with kind codes (0=Text,1=CondVideo,2=RefAudio,3=Audio,4=Video) and img/audio update flags (0=cond,1=target) |
| conditioning + elementwise | RMSNorm relL2 < 1e-4; GEMM sequential bit-exact (~0 relL2) |
| pipeline orchestration | configure → prepare → run → release; is_prepared toggles; run reaches device boundary (stub "needs B70/SYCL" expected on host) |

## Cross-validation vs ComfyUI / torch gold (owner venv, read-only)

- Packed layout position_ids/segments byte-identical to xuan `build_h3_multimodal_packed_layout`.
- Sampler sigmas identical to xuan `build_simple_sigmas`.
- Tokenizer output identical to Qwen BPE on same vocab/merges.

## B70 tests (when ported to SYCL)

- End-to-end two-pass 1088p generation vs ComfyUI gold: relL2 ≤ 3e-3 video, ≤ 3e-3 audio.
- Each SYCL kernel launch ≤ 98,304 work-items (SYCL profiler).
- Single weight copy via pinned staging; no weight overcommit.
- VRAM peak < budget (32 GiB B70); stage isolation (A/B1/C/B2/D release between stages).

## Acceptance

- All host unit tests pass.
- Orchestration flow (configure/prepare/run/release) completes without crash.
- Device-module stubs return clear "needs B70/SYCL" errors (not silent failures).
- API signatures stable with item 33 `module_interfaces.hpp`.
