# Phase 19 (item 87) — host build + host tests summary

- Snapshot: `xpu/phase19/snapshot/` (phase18 snapshot + 26 `xpu/phase19/patches/p19_*.patch`
  + `xpu-superbuild/cmake_shim/` + `xpu-superbuild/scripts/phase19_setup_shim.sh`).
- Configure on B70: `cmake --preset b70` with the snapshot's cmake_shim auto-detected
  (`XPU_USE_CMAKE_SHIM=ON`), `XPU_USE_XMX_KERNELS=ON` (XMX_KERNELS_DIR auto), `XPU_VAE_USE_ONEDNN=ON`
  (dnnl found through the shim). Log: `logs/configure.log`.
- Build: 59 targets -> **59 BUILT / 0 FAILED** (`logs/target_status.txt`, `logs/build_<target>.log`).
  `xpu_fusion` and `xpu_lora_upscale` now compile with `-fsycl` (genex Intel,IntelLLVM);
  XMX-aware targets compile with `-DXPU_USE_XMX_KERNELS=1`.
- Host tests (CPU only, host-stub binaries): **14/14 exit 0, 444 checks / 0 failed**
  (`logs/host_test_outputs_p19.txt`). CTest: 14/14 (`logs/ctest_p19.txt`).
- Fixed the 4 pre-existing failures: cross-attn 18/18, addguide-reinject 14/14, audio-vae 24/24,
  lora-upscale 13/13 (details in `XPU_PORT_PHASE19.md` §2 and `xpu/phase19/patches/README.md`).
- No GPU kernel was executed; B70 stayed up, GPU idle, owner containers healthy, no zombie.
- Reproduction scripts: `configure_b70_p19.sh`, `build_all_targets_p19.sh`, `run_host_tests_p19.sh`.
