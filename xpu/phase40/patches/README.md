# phase40 patches — xpu-superbuild integration (CPU-only)

All patches are relative to the phase27 snapshot (`xpu/phase27/snapshot/`) and
apply with `git apply -p1`:

| patch | scope | notes |
|---|---|---|
| `p40_merged_xpu-qwen3vl-encoder.patch` | xpu-qwen3vl-encoder | phase39 validated TE tree (phase26 gold-faithful + phase36 mmap/ILP + phase38 host tests + NIMNIM TE1 xmx compile fixes) |
| `p40_merged_xpu-av-vd.patch` | xpu-av-vd | phase37 validated tree (audio decode fast default off; video decoder gold parity 2.48e-3 fast) + `XPU_AV_VD_USE_ONEDNN` host-build guard (default OFF -> scalar fallback) |
| `p40_merged_xpu-vae-perf-opt.patch` | xpu-vae-perf-opt | phase37 validated tree |
| `p40_merged_xpu-video-vae-encode.patch` | xpu-video-vae-encode | phase34 validated tree (tiled encode + per-layer lifetime) |
| `p40_merged_xpu-sparse-attn.patch` | xpu-sparse-attn | phase30 validated perf2 R2 tree |
| `p40_merged_xpu-audio-vae-encode.patch` | xpu-audio-vae-encode | phase31 lineage driver tree + CMakeLists lineage sources (host + sycl targets) |
| `p40_superbuild_common_sycl_stub.patch` | xpu-superbuild/common/sycl/sycl.hpp | host stub: sycl::exp/sqrt/sin/cos/tanh/pow/log/fmax/fmin + typed USM allocators |
| `p40_xpu-longctx_host_dup_const.patch` | xpu-longctx/src/sycl_kernels.cpp | remove duplicate const on `__global` params for the host-stub path |

No GPU work was performed in this phase. No commit.
