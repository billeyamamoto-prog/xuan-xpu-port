# Phase 16 — xpu-superbuild host build & host tests (B70, CPU only)

Date: 2026-12-23 (UTC) · Worker: xuan-xpu-port worker (task `task_5bd5b99652ee`, dispatch `ctx_18d75cc08def`)
Host: B70 (Arc Pro B70, oneAPI 2026.2 / dnnl 2026.1.1 present but **not used** — this phase is CPU-only).
`g++ 13.3.0`, `cmake 3.28.3`, `ninja 1.11.1`. No GPU kernel was launched; B70 stayed up; owner containers
(`open-webui`, `artex*`, `juice-shop`) stayed healthy; `sudo -n docker ps` / `ss -ltn` pre-check clean.

Snapshot: `/tmp/xuan-xpu-p16/` on B70 (copied from cubi `/home/node/.orca/bots/bot-2/` at 03:55 UTC;
the bot directory kept changing afterwards — 外鄉人 was updating it in parallel — so the snapshot is frozen).
The snapshot tarballs (`xpu-*.tar.gz` inside the snapshot) are the pristine originals; patches in
`xpu/phase16/patches/` are diffs against those (one per module).

## Result summary (host/CPU)

| Item | Result |
|---|---|
| CMake configure of `xpu-superbuild` (host preset) | **OK** after 6 configure-level fixes (see below) |
| Host targets built | **29 BUILT / 18 FAILED** (the 18 are SYCL-device-kernel modules; see table) |
| Host test binaries | **9 / 9 PASS** (0 failures): cli_runner 53, conditioning 11, controlnet 35, elementwise 23, pipeline_integration 41, preprocess 40, stage_runtime 45, vmm 94, xmx_kernels 14 → **356 checks passed, 0 failed** |
| missing-modules host CLIs | built: `tokenize`, `sample_schedule`, `muxer`, `convert_weights`; smoke-tested `sample_schedule` (sigma table), `muxer` (with/without audio → mp4), `tokenize` (byte-level BPE ids) — OK |
| Python | `ast.parse` OK for all 14 `python/*.py`; python sampler self-test OK; python muxer (with/without audio) OK after arg-parsing fix; python tokenizer needs a GPT-2 byte-mapped vocab (harness synthetic fixture is a toy → KeyError, expected) |
| validation harness (`harness_core.py --root <snapshot> --build host --test host`) | ran after fixing its env→compiler None fallback; report: PASS 1, FAIL 15, SKIP 12 — **standalone** per-module build model, not the superbuild (details below) |
| GPU | none. GPU left idle. |

The validation harness builds each module **standalone** (`cmake -S <mod>`, or `g++ <test> src/*.cpp`
without the superbuild include paths) and therefore fails modules that only build in the superbuild
context. The authoritative host result for this phase is the superbuild table below.

## Superbuild host target status (`cmake --build build/host --target <t>`)

BUILT (29):
`xpu_vmm_staging_allocator_host`, `xpu_te_vae_stage_runtime_host`, `xpu_conditioning_host`,
`xpu_conditioning_test`, `xpu_elementwise_host`, `xpu_elementwise_test`, `xpu_preprocess_host`,
`xpu_preprocess_test`, `xpu_pipeline`, `xpu_pipeline_integration_host`, `xpu_pipeline_integration_test`,
`xpu_cli_runner`, `xpu_cli_runner_host`, `xpu_cli_runner_test`, `xpu_controlnet_host`,
`xpu_controlnet_test`, `xpu_lora_upscale`, `xpu_missing_modules_host`, `xpu_xmx_kernels_host`,
`xpu_xmx_kernels_test`, `test_stage_runtime`, `test_vmm_staging_allocator`, `tokenize`,
`sample_schedule`, `muxer`, `convert_weights`, `xpu_validation_harness_python`,
`xpu_comfyui_gold_probe_python`, `xpu_addguide_multiref_python`.

FAILED (18 ∶ all require the real SYCL compiler / device path; host stub cannot compile SYCL device code):
`xpu_av_vd`, `xpu_video_vae_encode`, `xpu_longctx`, `xpu_fusion`, `xpu_qwen3vl_encoder_host`,
`xpu_audio_vae_encode_host`+`_test`, `xpu_bf16_attn_host`, `xpu_sparse_attn_host`,
`xpu_addguide_multiref_host`, `xpu_cross_attn_grounding_host`+`_test`, `xpu_addguide_reinject_sycl_kernels_host`+`_test`,
`xpu_lora_upscale_sycl_kernels_host`+`_test`, `xpu_conditioning_elementwise_sycl_kernels_host`+`_test`.

Root cause of the FAILED group: their sources use real SYCL device syntax (`q.parallel_for`,
`sycl::handler`, `nd_item<1>`, `sycl::event`, `local_accessor`, `__global`, `__sycl_inline__`, …) and the
superbuild's host stub (`common/sycl/sycl.hpp`, `common/sycl_compat.hpp`) only provides
`sycl::queue` (memcpy/wait), `malloc_device/host/free` and the host bf16 type. They need `icpx -fsycl`
(B70 `XPU_BUILD_SYCL=ON` path), not a code fix for the host build. This matches module_config
`NEEDS_B70=TRUE` for these modules. (Phase 15 already validated `xpu-av-vd` with a separate `icpx` build.)

## Fixes applied to the snapshot (patches: `xpu/phase16/patches/p16_<module>.patch`)

### Superbuild CMake (configure-blocking)
1. `xpu-superbuild/CMakeLists.txt`: `continue  # comment` → `continue()` — CMake 3.28 parses the
   comment as an argument to `continue` and then errors "Expected '(' got newline".
2. `xpu-superbuild/cmake/module_config.cmake`: module `MODULE_*_DIR` values `"../xpu-…"` resolved one
   level **above** the bot root (they resolve against `${CMAKE_SOURCE_DIR}/..`, i.e. the bot root, so they
   must be `"xpu-…"`). Also normalized the bot root before `get_filename_component(... ABSOLUTE BASE_DIR)`
   (CMake 3.28 mishandles a BASE_DIR that ends in `..`).
3. `xpu-superbuild/CMakeLists.txt`: `add_subdirectory(<abs module>)` needs an explicit binary dir for
   an out-of-tree source → added `${CMAKE_CURRENT_BINARY_DIR}/${mod}`.
4. 8 module `CMakeLists.txt` files had `//` comment lines (not CMake syntax) → `#`: xpu-conditioning,
   xpu-qwen3vl-encoder, xpu-xmx-kernels, xpu-pipeline-integration, xpu-video-vae-encode, xpu-av-vd,
   xpu-cross-attn-grounding, xpu-audio-vae-encode.
5. Invalid generator expression `$<CXX_COMPILER_ID:Intel,-fsycl>` (comma = 2nd argument) →
   `$<$<CXX_COMPILER_ID:Intel>:-fsycl>` in xpu-longctx, xpu-lora-upscale, xpu-video-vae-encode,
   xpu-av-vd, xpu-fusion.
6. `xpu-cli-runner`: the unit-test executable linked an EXECUTABLE target `xpu_cli_runner` → added a
   `xpu_cli_runner_host` static library (cli_runner.cpp), executable links it (main.cpp only).
7. `xpu-superbuild/common/sycl/sycl.hpp` + `common/sycl_compat.hpp`: host `__hip_bfloat16` was
   `using = uint16_t`, conflicting with the module `struct __hip_bfloat16 { uint16_t bits; }`
   (bf16_rne.hpp / bf16_compat.hpp / xmx_compat.hpp) → now the stub defines the struct convention
   (with `uint16_t` and `float` explicit ctors + `explicit operator float()`), guarded by the
   `__hip_bfloat16__` macro; the module bf16 headers also `#define __hip_bfloat16__ 1` after their
   own definition so whichever comes first wins (no ODR conflict).
8. `xpu-xmx-kernels/include/xmx_compat.hpp`: `#if __has_include(<sycl/sycl.hpp>)` skipped its own
   `sycl::queue` forward decl but never included the header → now `#include <sycl/sycl.hpp>` when
   available (stub on host), else the minimal decl.
9. `xpu-lora-upscale`: `hipStream_t stream` (AMD HIP leftover) → `queue& stream` (SYCL; unused in the
   host skeleton).
10. New dependency links (guarded by `if(TARGET …)`, so standalone builds still work):
    `xpu-pipeline` → `xpu_vmm_staging_allocator_host`; `xpu-te-vae-stage-runtime` →
    `xpu_vmm_staging_allocator_host`; `xpu-pipeline-integration` → pipeline / missing-modules /
    conditioning / preprocess / elementwise; `xpu-cli-runner` → same + pipeline-integration;
    new `xpu_missing_modules_host` static library target in xpu-missing-modules (the module only
    had 4 executables), executables link it.

### Module sources (real delivered bugs)
- **xpu-conditioning** (`conditioning_xpu.cpp`): `SafetensorsView` had no default ctor (deleted copy +
  user dtor) → added `= default`; variable named `or` (C++ alternative token) → `orow`;
  `sycl::queue{}` rvalue bound to `queue&` → named local; local `W` shadowed a parameter → `wp_w/wp_b`;
  the host reference helpers (`gemm_*_bf16_out`, `rmsnorm_bf16`) were anon-namespace and undeclared
  → moved to external linkage and declared in `conditioning_xpu.hpp`; added
  `bf16_to_f32_portable(uint16_t)` overload. Tests: `f32_to_bfloat16_portable` typo; bf16 RNE
  expectations were wrong (0.5/1.5/2.5/3.5 are exactly representable in bf16); references used
  un-rounded f32 inputs; comparisons used `reinterpret_cast<const float*>` on bf16 storage → `to_f32`.
- **xpu-elementwise**: tests only (same type/semantics fixes as above: bf16 expectations, `to_f32`
  comparisons, bf16-rounded references, lvalue queue).
- **xpu-preprocess** (`preprocess_xpu.cpp`): `out.packed.seq_len` no longer exists in the
  `PackedLayout` struct → derive from `position_ids.size()`; fixed off-by-one for `img_pos` /
  `audio_pos`; malformed prompt tags (`<Picture >` / missing `>`) silently skipped → now return an
  error (matches xuan `validate_h3_multimodal_prompt_tags`); test: `using std::string` + `<string>`,
  corrected wrong expectations (short-edge 2048 align semantics 3872×2048; x32 nearest align;
  5 frames → latent_t=2; 4 presentation items; `err.clear()`).
- **xpu-vmm-staging-allocator**: `PinnedStaging()` declared but never defined → added definition;
  test CMake compiled the .cpp twice (test source + linked lib) → dropped the duplicate source;
  tests used unaligned stack buffers although the arena aligns the absolute address (like xuan
  `StaticArena`, whose device base is 256-aligned) → `alignas(256)`; corrected the expected
  bump-allocator offsets (DESIGN 2.1: alignment padding only, no size-class rounding) and
  `check_memory_budget` headroom expectation.
- **xpu-te-vae-stage-runtime** (`stage_runtime.cpp` / `stage_runtime.hpp`): duplicate definitions of
  `StageContext` ctor/alloc_activations/used/remaining (inline in header) → removed from cpp;
  lambda `view_ptr` types `__hip_bfloat16**` → `const __hip_bfloat16**`; `std::vector<const
  std::vector<const float*>>` (illegal const value_type) → `std::vector<std::vector<const float*>>`;
  staged a `norm1_b` that neither exists in the signature nor in the ViT3D RMSNorm spec → removed;
  `dtype_size` / `tensor_nbytes` moved out of anon namespace + declared in the header; tests: added
  the missing 7th (qw, qs) pair, added 2 missing nullptr args for the video-VAE-encoder call,
  OOM boundary check fixed (256-byte rounding: 50→256 fits exactly).
- **xpu-pipeline** (`xpu_pipeline.cpp`, `module_interfaces.hpp`, `module_stubs.cpp`): `is_prepared()`
  was inline referring to a non-existent `prepared_` → declared, defined in cpp (`impl_ &&
  impl_->prepared`); `VmmStagingAllocator`/`VmmArenaConfig`/`check_memory_budget` used unqualified →
  `using`; `Pipeline(Pipeline&&)`/move-assign declarations lacked the cpp's non-noexcept spec;
  `im.te->encode(prompt, token_ids, err)` (ITokenizer signature) → `im.tok->encode(...)`;
  `(void)pass2_steps` → `im.cfg.pass2_steps`; added `plan_device_bytes` to `ITextEncoder` (other
  module interfaces already had it) + `TextEncoderStub`; tokenizer fallback: if the tokenizer is
  not loaded (no vocab), fall back to per-byte ids so the host-stub orchestration still reaches the
  device boundary.
- **xpu-pipeline-integration**: includes `"xpu_pipeline/module_interfaces.hpp"` and
  `"xpu_pipeline_integration/pipeline_integration.hpp"` (dir-prefixed, but the module include dirs
  are flat) → flat include; added `using xpu_pipeline::{Pipeline,PipelineConfig,PipelineResult}`;
  `SyntheticModelSpec` was missing `pass2_*`, `prompt`, `ref_images/videos/audios` fields;
  `build_conditioning_inputs` parameter names were commented out and several `xpu_preprocess`
  usings were missing; raw-string literal delimiter collided with an embedded `)"` → `R"J(...)J"`;
  missing `<fstream>`; `err` used as pointer and as string; tokenizer vocab path handling (accepts
  both a directory and explicit vocab+merges files via new `HostTokenizer::load_files`);
  `HostTokenizer::Impl` / `HostSampler::Impl` were never created (`impl_` nullptr → segfault) →
  user-provided ctors in the .cpp that `make_unique<Impl>()`; test: synthetic vocab must cover the
  prompt's characters, `err.clear()` before the pack-layout checks.
- **xpu-missing-modules**: tokenizer `add_special_tokens` field (lives in the config) → member
  `add_special_tokens_` set in `load()`; `flush_word` lambda returned void/bool inconsistently →
  explicit `-> bool`; the GPT-2 byte map only emitted ~191 chars and was indexed `bm_.bs[0..255]`
  out of bounds (ASAN heap-buffer-overflow at load) → correct 256-entry GPT-2 mapping, restructured
  `ByteMap` to per-byte UTF-8 strings + inverse map (code points ≥ 0x100 are not single bytes), and
  decode reworked accordingly; sampler: undefined `build_simple_sigmas` → `simple_scheduler_from_table`,
  `build_schedule` now treats its `sigmas_v` as in/out (explicit schedule supported); muxer: missing
  `<fcntl.h>`, `have_audio` vs `have_audio_tmp`; weight_converter: `STensor` was a private nested
  class used at namespace scope → moved to namespace scope, added `json_escape(const string&)`
  returning string, `*err <<` → `*err =`; CMake standard 17 → 20 (`std::bit_cast`); muxer CLI
  argument parsing inverted (checked argv[argi+1] for `.mp4` then took argv[argi]) → fixed in
  `tools/muxer_main.cpp`.
- **xpu-cli-runner**: dir-prefixed includes → flat; `CLIRunner::run_cli_main` declared as a free
  function but used as a static member (and main.cpp calls `CLIRunner::run_cli_main`) → added a
  public static member declaration; `CLIRunner::now_ms()` was declared but only a free function in
  anon namespace existed → defined the member; link sibling modules (see CMake above); test:
  `parse_cli(6, …)` with a 7-element argv (→ 7), `--1088p` height expectation 1080→1088, frame
  snap expectation 249→260 (249 is not 17k+5), `<cmath>`.
- **xpu-controlnet**: `pcfg` typo → `pcfg_`; `inject_into_packed_layout` assigned
  `resolved.cond_segment_index` through a `const&` → non-const param; test: `<algorithm>` include,
  small-image align expectation (x32 nearest → 96), segment kind index (3rd field).
- **xpu-xmx-kernels** tests: `sycl::queue{}` lvalues, `out_W` → `oW`, bf16 expectations, bf16
  references, `to_f32` comparisons (xmx_compat sycl include fix above).
- **xpu-lora-upscale**: `STensor` as `unordered_map` (map API used on a vector), `dtype_code` /
  `dtype_size` forward declarations before the class, `SafetensorsView` default ctor, `pstr(s,
  i+1, …)` rvalue → temp, `is_probed_and_ready` / `upscale_needed` inline-in-header re-defined in
  cpp → removed duplicates, `estimate_vram_budget` return type `UpscalerVramBudget` (header/DESIGN) and
  `return b;`.
- **xpu-validation-harness**: `env_values.get("compiler_host", default)` returned `None` (key exists,
  value None) → `or` fallback for compiler_host / compiler_sycl / python3 (harness crash fix).

## Still failing / out of scope (need B70 SYCL compiler or GPU/weights/gold)
- **SYCL device-kernel modules (18 host targets)** — compile with `icpx -fsycl` on B70 with
  `XPU_BUILD_SYCL=ON`; the host stub cannot compile `parallel_for`/`nd_item`/`sycl::event`/
  `local_accessor`/`__sycl_inline__` constructs. Affected: av-vd, video-vae-encode, longctx, fusion,
  qwen3vl-encoder, audio-vae-encode, bf16-attn, sparse-attn, addguide-multiref, cross-attn-grounding,
  addguide-reinject-sycl-kernels, lora-upscale-sycl-kernels, conditioning-elementwise-sycl-kernels.
  Their real parity/device tests need B70 + weights + gold (not run this phase).
- **Requires B70 / weights / gold**: av-vd (audio/video VAE), video-vae-encode, qwen3vl-encoder,
  audio-vae-encode, lora-upscale (weights), comfyui-gold-probe (gold).
- **Python tokenizer** could not be run against a real Qwen vocab (no public vocab/merges file found
  under `/home/imbelliz/h3-intel`; the harness synthetic vocab is a toy without GPT-2 byte-mapped
  characters → `KeyError`). Needs the public Qwen3-VL vocab/merges.
- `harness_core.py` standalone build/test path fails for most modules by design (it does not use the
  superbuild context / include dirs); only reported as informational here.
- `xpu-comfyui-gold-probe`, `xpu-validation-harness` are Python-only (no CMake build).

## Next steps (Phase 17 candidates)
1. `source /opt/intel/oneapi/setvars.sh && cmake --preset b70 && cmake --build build/b70` for the SYCL
   targets (icpx) — the same patches should apply; verify the `$<$<CXX_COMPILER_ID:Intel>:-fsycl>`
   expression and the `SYCL::sycl` target linkage for these modules.
2. Validate on B70 GPU (one process/handle, ≤98,304 work-items/launch, VRAM<24 GB): av-vd audio/video
   VAE parity vs ComfyUI gold (Phase 15 already did via a separate driver), video-vae-encode,
   qwen3vl-encoder, audio-vae-encode, lora-upscale, bf16-attn/sparse-attn.
3. Wire the `xpu-superbuild` host targets into CI (host-only, no GPU) as a regression gate — currently
   a list of 29 targets / 9 test binaries is green.
4. Feed the fixed snapshot back to 外鄉人 (bot-2) — note bot-2 changed after our snapshot, so a fresh
   sync/diff is required; do not modify the bot directory.
5. Python-side: add real Qwen vocab/merges fixtures (public) for the tokenizer test; fix the harness
   standalone build path or make it drive the superbuild.

## Files
- `xpu/phase16/patches/p16_<module>.patch` — unified diffs (a/b prefixes) against the snapshot tarballs.
- `xpu/phase16/snapshot/` — the patched snapshot (copy of `/tmp/xuan-xpu-p16` minus build dirs/logs).
- `samples/p16_superbuild_host/results/final_build_all.log` — full `cmake --build build/host` log.
- `samples/p16_superbuild_host/results/harness_results/` — harness `REPORT.md` + `results.json` + logs.
- `samples/p16_superbuild_host/logs/target_status.txt` — per-target BUILT/FAILED status.
- `samples/p16_superbuild_host/logs/host_test_outputs.txt` — all 9 host test-binary outputs.
- `samples/p16_superbuild_host/logs/python_tool_results.txt` — ast.parse, python + C++ CLI smoke tests.

B70 `/tmp/xuan-xpu-p16` is left in place for the coordinator to inspect (snapshot + build/host);
it can be deleted when no longer needed.
