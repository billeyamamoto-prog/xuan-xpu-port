# samples/p22_nimnim_build — Phase 22 build/test logs (CPU only, no GPU kernel)

Phase 22 integrates the two NIMNIM-delivered modules (`xpu-vae-perf-opt`,
`xpu-sparse-attn`) into the phase-21 snapshot and compiles them on B70 with
oneAPI 2026.2.1 / oneDNN 2026.1 (icpx -fsycl).  **No GPU kernel was run**: the
only executions are CPU host tests / ctest (host stub queue, no device queue).

## What is here

| path | contents |
|---|---|
| `logs/target_status.txt` | per-target build result: **63 BUILT / 0 FAILED** (phase 19's 59 + 4 new: `xpu_sparse_attn_test`, `xpu_vae_perf_opt_host`, `xpu_vae_perf_opt_sycl`, `xpu_vae_perf_opt_test`) |
| `logs/targets.txt` | the 63 non-object targets that were built |
| `logs/build_<target>.log` | per-target `make <target> -j6` log (63 files) |
| `logs/p22_configure3.log` | the clean `cmake --preset b70` configure (the final one: XPU_USE_ONEDNN=ON, XPU_USE_XMX_KERNELS=ON for the vae sycl target); `p22_configure.log` / `p22_configure2.log` are the earlier attempts before the DNNL_FOUND fix |
| `logs/p22_ctest.txt` | `ctest --output-on-failure`: **16/16 passed** (14 phase-19 tests + `xpu_sparse_attn_test` + `xpu_vae_perf_opt_test`) |
| `logs/p22_host_test_xpu_vae_perf_opt.txt` | `xpu_vae_perf_opt_test`: **87 passed / 0 failed** |
| `logs/p22_host_test_xpu_sparse_attn.txt` | `xpu_sparse_attn_test`: **38 passed / 0 failed** |
| `logs/p22_sa_compile_attempt{1..5}.log` | the iterated `icpx -fsycl` direct-compile logs for xpu-sparse-attn (attempt 1: 20 errors; final attempt 5: exit 0, 0 errors, 0 warnings) |
| `logs/p22_vpo_compile_attempt{1..4}.log` | the iterated `icpx` compile logs for xpu-vae-perf-opt (no gates → 20 errors; with `-DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS`: 1 error `make_engine(q)` → fixed; final exit 0) |
| `logs/p22_vpo_host_compile.log`, `p22_vpo_test_compile*.log` | host (g++ + superbuild stub) compile/test-iteration logs |
| `logs/p22_spirv_audit_sparse_attn.txt` | SPIR-V audit of the sparse-attn sycl object: OpTypePointer Workgroup (SC=4) ×5, OpControlBarrier ×20, `OpCooperativeMatrixMulAddKHR` ×5 (the XMX fused kernel is really in the device image) |
| `logs/p22_sa_old_compile.log` | the phase-21 `OLD-xpu-sparse-attn-p21` also does not compile with icpx (pre-existing: unknown `__hip_bfloat16`/`bf16` types) — the NIMNIM delivery is the first version that compiles |
| `logs/b70_safety_before.txt` / `b70_safety_final.txt` | B70 safety snapshots: uptime continuous, GPU idle 0%, `Engine reset`=21 (no new reset), 0 zombie, owner containers healthy |
| `scripts/sync_snapshot_p22.sh` | push `xpu/phase22/snapshot` → B70 `/tmp/xuan-xpu-p22` |
| `scripts/configure_b70_p22.sh` | `phase19_setup_shim.sh` + `cmake --preset b70` |
| `scripts/build_all_targets_p22.sh` | per-target `make` loop → `target_status.txt` (63 BUILT) |
| `scripts/run_host_tests_p22.sh` | the two module host tests + ctest |
| `scripts/spv_stat.py`, `spv_detail.py` | tiny SPIR-V opcode/storage-class counters used for the audit |

## B70 `/tmp/xuan-xpu-p22`

Kept on B70 for inspection (like `/tmp/xuan-xpu-p19` and `/tmp/xuan-xpu-p21`):
the snapshot + `xpu-superbuild/build/b70` (the 63-target build) + `logs/` +
`build_all_targets_p22.sh`.  Safe to delete (`rm -rf /tmp/xuan-xpu-p22`) when
no longer needed — it is not referenced by anything.

## Reproduce

```bash
bash samples/p22_nimnim_build/sync_snapshot_p22.sh
bash samples/p22_nimnim_build/configure_b70_p22.sh /tmp/xuan-xpu-p22
ssh b70 'bash /tmp/xuan-xpu-p22/build_all_targets_p22.sh /tmp/xuan-xpu-p22 /tmp/xuan-xpu-p22/logs'
bash samples/p22_nimnim_build/run_host_tests_p22.sh /tmp/xuan-xpu-p22
```
