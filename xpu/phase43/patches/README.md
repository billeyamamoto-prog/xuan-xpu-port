# Phase 43 (item 128) patch

`p43_real_adapter_idit.patch` — unified diff **relative to the phase-42 state**
(the phase-40 snapshot `/tmp/xuan-xpu-p40/snap` plus `xpu/phase42/patches/
p42_pipeline_stages.patch`).  Apply with `patch -p1` from a tree whose root
contains `xpu-pipeline/`, `xpu-pipeline-integration/`, `xpu-superbuild/`:

```bash
cd <phase42-tree-root>
patch -p1 < xpu/phase43/patches/p43_real_adapter_idit.patch
```

Verified on B70: `patch -p1 --dry-run` against a copy of the phase-42 state
(p40 snapshot + p42 patch) applies all 14 files cleanly (rc 0).

Contents (14 files):
- `xpu-pipeline/include/dit_adapter.hpp` (new) — IDiTBackend seam, DiTForwardArgs
  (incl. CFG), RealDiTAdapter (IDiT adapter), CpuReferenceDiTBackend (host CPU),
  P6DiTBackend declaration (device backend seam -> existing p6/p13b DiT).
- `xpu-pipeline/src/dit_adapter.cpp` (new) — the above implementation.
- `xpu-pipeline/include/module_interfaces.hpp` — additive IDiT hooks:
  `forward_step_cfg()` (CFG-aware, default forwards to forward_step) and
  `configure_latent_geometry()`; AudioLatent::pcm/pcm_channels/pcm_samples.
- `xpu-pipeline/include/stage_plan_manager.hpp` / `src/stage_plan_manager.cpp`
  — StageBufferAllocator seam (HostStubStageBufferAllocator,
  SyclStageBufferAllocator) wired into StagePlanManager load/finish
  (stage boundary malloc/free).
- `xpu-pipeline/src/xpu_pipeline.cpp` — CFG wiring in the B1 loop
  (forward_step_cfg when cfg_active), configure_latent_geometry, HostMux PCM
  TODO note.
- `xpu-pipeline-integration/include/host_modules.hpp` — P3 real adapter fixes:
  include hoist out of the namespace (sycl_compat / module headers), fail_nq,
  bf16 via .bits, AudioVaeXpu::encode signature + encode workspace,
  VideoVaeAdapter q_->memcpy, plan_device_bytes on HostTextEncoderAdapter,
  xpu_pipeline::Pipeline qualification.
- `xpu-pipeline-integration/src/host_modules.cpp` — matching .cpp fixes
  (include hoist, bf16 .bits, xpu_pipeline::Pipeline) + HostMux PCM preference.
- `xpu-pipeline-integration/src/pipeline_integration_main.cpp` — fix invalid
  `{ ... } else { ... }` real-modules branch, remove in-function include.
- `xpu-pipeline-integration/CMakeLists.txt` — real-modules target definition
  ordering (after add_library), include dirs (vmm/common), link real module
  host libs, register the two new tests.
- `xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp` (new) — 102
  assertions host test (adapter lifecycle/fallback/CFG/allocator/pipeline).
- `xpu-pipeline-integration/tests/test_p43_real_adapters.cpp` (new) — 25
  assertions P3 real-adapter smoke (only built when real modules ON).
- `xpu-pipeline/CMakeLists.txt` — add src/dit_adapter.cpp; skip already-added
  modules in the real-modules block.
- `xpu-superbuild/CMakeLists.txt` — XPU_PIPELINE_USE_REAL_MODULES option +
  pre-registered XPU_SUPERBUILD_ADDED_DIRS property; ctest list adds the two
  new tests.
