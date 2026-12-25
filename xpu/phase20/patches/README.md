# Phase 20 patches (relative to xpu/phase19/snapshot/)

These are the phase-20 working-tree changes; `xpu/phase20/snapshot/` = phase19
snapshot + these changes.

| file | contents |
|---|---|
| `p20_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch` | replaced the original sub-group-strided `bf16_flash_kernel` (never ran; had per-lane online-state divergence and a `reduce_over_group` over a non-complete subgroup) with a device-clean scalar kernel: one work-item per (q-row, head), serial online softmax per work-item, K/V staged in a 64x128 bf16 SLM tile, one launch per call with `gws = S*H` (<= 98,304 cap). `launch_attn_bf16_flash_xpu` now submits `nd_range<1>(gws, 64)` with the two local_accessors. **This kernel crashed the host process (segfault) and triggered 2 xe engine resets on B70 in the phase-20 smoke — see XPU_PORT_PHASE20.md §4; not re-run.** |

New phase-20 files (not patches; they are new, and all live in
`xpu/phase20/snapshot/`):

| path | contents |
|---|---|
| `xpu-elementwise/src/elementwise_xpu_sycl.cpp` | device kernels for the elementwise ops (RMSNorm, QK RMSNorm+RoPE, SwiGLU, residual, gated residual, bf16 GEMM), 1 work-item per element, f32 acc + bf16 RNE output. Compiled only into the phase-20 smoke binaries. |
| `p20_smoke/smoke_common.hpp` | host-side helpers: CPU bounds/pointer/bytes/work-item checks, bf16 bit utils, deterministic synthetic fill, f32/bf16 error metrics, timer. |
| `p20_smoke/smoke_elementwise.cpp` | GPU smoke for `xpu-elementwise` vs the host reference (`ElementwiseXpu` host-stub methods). |
| `p20_smoke/smoke_fusion.cpp` + `p20_smoke/fusion_sycl.cpp` | GPU smoke for `xpu-fusion`: device launchers for fused gated residual / GEMM+residual / MLP SwiGLU / down_proj+quant, vs host reference. |
| `p20_smoke/smoke_attn.cpp` | GPU smoke for `xpu-bf16-attn` vs `bf16_flash_reference_f32` (crashed, see report). |
| `p20_smoke/jm_gemm.hpp` | joint_matrix (XMX) bf16 GEMM helper (16x16x16 tiles, load/mad/store, epilogue), written for later `xpu-xmx-kernels` smoke; compiled + syntax-checked on B70 but never executed on GPU. |

Safety rules used throughout: device pointers only into kernels; `malloc_device` +
`queue::memcpy` staging; one process, one `sycl::queue`; single launch work-items
<= 98,304; VRAM < 2 GiB; synthetic data only (no owner weights, no model files).
