# phase41 patches — NIMNIM TE2 overlay + Phase 39 compile-fix re-merge (CPU-verified)

| patch | scope | notes |
|---|---|---|
| `p41_te2_overlay_plus_merge.patch` | `xpu-qwen3vl-encoder` | `diff -ruN a b` format; run `git apply -p1` from the TE tree root on a copy of `xpu/phase39/work/xpu-qwen3vl-encoder` -> reproduces `xpu/phase41/work/xpu-qwen3vl-encoder` exactly (verified: apply OK, `diff -rq` empty). |

Why: NIMNIM's `xpu-qwen3vl-encoder-te2.tar.gz` (NOTES-IMPL §10) is a diff on top of the phase 37 tree and does NOT contain the 12 classes of compile/API fixes the team applied in Phase 39. This patch is the phase 39 validated tree + the TE2 touched-surface overlay + those fixes hand-merged back:

- `src/xmx_fastpath.{hpp,cpp}`: TE2 global-block-id decode in both the joint_matrix kernel and the unpack kernel (int8 8x16x32, bf16 16x16x16), `TE_XMX_BF16_32x64=1` opt-in dispatch, `#include <cstdlib>`, safety comments; re-applied 2026.2 joint_matrix API spelling (`jm_ptr<T,AS>()` / `address_space_cast`, type-parameter layouts `row_major`/`col_major`, `joint_matrix_mad(sg, acc, ma, mb, acc)`), `using namespace sycl;`.
- `src/qwen3vl_encoder_xpu.cpp`: `TE_XMX_I8_ALLOW` gate — xmxi8 is xfail/fail-closed (runs the gold-faithful scalar pipeline) unless `TE_XMX_I8_ALLOW=1`.
- `tests/xmx_inspec_probe.cpp`: TE2 stepped fail-safe ladder (guard bands 1 MiB y/scratch + 64 KiB inputs, 0x5A sentinel, NaN canary y, host_task marker polled with `TE_XMX_PROBE_TIMEOUT_S` (default 30 s), unbuffered, stop-at-first-failure, exit codes 0/1/2/3) with the Phase 39 validated in-spec checks kept in `main()` before the ladder; 32x64 opt-in only with `TE_XMX_PROBE_32x64=1` (always last); bf16 alias `::__hip_bfloat16`.
- `tests/xmx_reference.hpp`, `tests/test_xmx_tiling.cpp`, `tests/test_xmx_emulation.cpp`: global block decode (`base + blk`), multi-launch decode-contract test, multi-launch shapes {8,99200,32} (int8) and {32,99200,32} (bf16); `using namespace xpu_qwen3vl;`.
- `tests/test_end_to_end.cpp`: kept Phase 39 validated version + TE2 xmxi8 fail-closed assertions (unset `TE_XMX_I8_ALLOW` -> xmxi8 == scalar bit-exact; `=1` -> == i8scalar bit-exact).
- `NOTES-IMPL.md`, `README.md`, `tests/README.md`: TE2 docs.

Kept from Phase 39 validated tree (not in TE2 copy): `CMakeLists.txt` (p38 host test targets), `tests/run_tests.sh` (4 build_and_run incl. `src/xmx_fastpath.cpp`), `tests/test_kernels_oracle.cpp`, `tests/host_gemm_modes_test.cpp`, `tests/host_mmap_reader_test.cpp`, `tests/sycl_stub/`, `src/sycl_kernels.{hpp,cpp}`, `src/xmx_tiling.hpp`, `include/qwen3vl_encoder_xpu.hpp`.

No commit.
