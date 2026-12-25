# Phase 16 patches — xpu-superbuild host build fixes

Each `p16_<module>.patch` is a unified diff against the pristine snapshot tarball
(`xpu-<module>.tar.gz`, copied from `/home/node/.orca/bots/bot-2/` at 2026-12-23 03:55 UTC)
with `a/` / `b/` prefixes, i.e. apply from the snapshot root:

```bash
cd /tmp/xuan-xpu-p16
for p in .../xpu/phase16/patches/p16_*.patch; do patch -p1 < "$p"; done
```

| patch | what it fixes |
|---|---|
| `p16_xpu-superbuild.patch` | `continue`→`continue()`; module DIR paths + bot-root normalization (CMake 3.28 `BASE_DIR` `..`); `add_subdirectory` binary dir; shared `sycl.hpp`/`sycl_compat.hpp` bf16 struct convention (`__hip_bfloat16__` macro guard) |
| `p16_xpu-conditioning.patch` | default ctor, `or` keyword var, queue rvalue, W shadow, host-reference helpers moved out of anon namespace + declared; tests (bf16 expectations, `to_f32`, bf16-rounded refs) |
| `p16_xpu-elementwise.patch` | tests only (bf16 type/semantics fixes) |
| `p16_xpu-preprocess.patch` | `packed.seq_len` → `position_ids.size()`; `img_pos`/`audio_pos` off-by-one; malformed tag → error; tests (expectations, string include, err.clear) |
| `p16_xpu-vmm-staging-allocator.patch` | `PinnedStaging()` definition; duplicate .cpp in test target; aligned test buffers; expectation fixes |
| `p16_xpu-te-vae-stage-runtime.patch` | duplicate `StageContext` defs; lambda pointer types; `vector<const vector<…>>`; `norm1_b` removal; `dtype_size`/`tensor_nbytes` declarations; test arg counts |
| `p16_xpu-pipeline.patch` | `is_prepared()` def; VMM usings; move-ctor spec; `im.tok->encode`; `cfg.pass2_steps`; `ITextEncoder::plan_device_bytes`; `TextEncoderStub`; tokenizer fallback; link VMM |
| `p16_xpu-pipeline-integration.patch` | flat includes; using declarations; `SyntheticModelSpec` fields (pass2_*, prompt, refs); preload usings; raw-string delimiter; `<fstream>`; err type; tokenizer load paths (dir or files) + `load_files`; null `impl_` ctors; test vocab/err.clear |
| `p16_xpu-missing-modules.patch` | tokenizer `add_special_tokens_`, `flush_word` bool, GPT-2 256-entry byte map + `ByteMap` restructure; sampler `simple_scheduler_from_table` + in/out sigmas; muxer `<fcntl.h>`, `have_audio_tmp`; weight_converter `STensor` scope, `json_escape` overload, `*err =`; C++20; muxer CLI arg parsing |
| `p16_xpu-cli-runner.patch` | includes; `run_cli_main` static member; `now_ms` member; CMake links; test argc/height/frame-snap |
| `p16_xpu-controlnet.patch` | `pcfg_` typo; non-const resolved param; test include + expectations |
| `p16_xpu-xmx-kernels.patch` | `xmx_compat.hpp` sycl include; tests (queue lvalue, `oW`, bf16 expectations/refs) |
| `p16_xpu-lora-upscale.patch` | `hipStream_t`→`queue&`; `STensor` map; dtype forward decls; default ctor; `pstr` rvalue; duplicate inline defs; `estimate_vram_budget` return type |
| `p16_xpu-audio-vae-encode.patch`, `p16_xpu-av-vd.patch`, `p16_xpu-cross-attn-grounding.patch`, `p16_xpu-fusion.patch`, `p16_xpu-longctx.patch`, `p16_xpu-qwen3vl-encoder.patch`, `p16_xpu-video-vae-encode.patch`, `p16_xpu-sparse-attn.patch` | only `//`→`#` comments and the `$<CXX_COMPILER_ID:Intel,-fsycl>` generator expression in their CMakeLists (their C++ still needs `icpx -fsycl` on B70; see REPORT) |
| `p16_xpu-addguide-reinject-sycl-kernels.patch`, `p16_xpu-conditioning-elementwise-sycl-kernels.patch`, `p16_xpu-lora-upscale-sycl-kernels.patch` | module bf16 header `#define __hip_bfloat16__ 1` guard (same as the other bf16 headers) |
| `p16_xpu-validation-harness.patch` | `env_values.get("compiler_host"/"compiler_sycl"/"python3", default)` returned `None` (key present with value None) → `or` fallback (harness crash fix) |

Note: the bot-2 directory changed after our snapshot (other work by 外鄉人); the patches are
relative to the snapshot tarballs, not to the current bot-2 content.
`xpu/phase16/snapshot/` is the patched snapshot for inspection.
