# Phase 76 patches (xuan-xpu-port, no commit)

p76_p10_long_dit_fused_kv_mlp.patch
  p10_long_dit.cpp (p75 src 4bb0b243 -> p76 34ba5c93): Phase-76 fused KV/MLP toggles.
    * include "dit_perf_opt.hpp" (p73 module, linked in libp10dit.so)
    * P10_USE_FUSED_KV / P10_USE_FUSED_MLP env toggles (default 0 = validated dense path untouched)
    * p10_layer_weights_view(BlockWeights) -> DitLayerWeights view (no copy)
    * p10_block KV pass: fused_kv -> launch_fused_kv_projection (per chunk; q_out->w.qf, k->w.kf, v->w.vf; vscale)
      fails closed: wrapper false -> g_fused_state_ok=false, g_fused_abort=true (p10_forward returns -1)
      P11_ATTN_MICRO bit1 on -> fused KV disabled (logged once) because the dense compact-kvc path is not parity-equivalent
    * p10_block MLP pass: fused_mlp -> launch_fused_mlp_swiglu per chunk into w.delta + validated gated_residual_p5 per chunk
    * opt-in parity gate P10_FUSED_PARITY_GATE=1: fused kf/vf (f16) vs dense rows relL2 <= 3e-3 (p73 harness tolerance)
      and fused delta (bf16) vs dense relL2 <= 3e-3; FAIL -> dense result re-materialised, toggle disabled for the process
    * p10_dense_kv_pass / p10_dense_mlp_pass / p10_dense_kv_materialize: verbatim copies of the dense loops (gate only)
    * p10_forward: abort (-1) when a fused wrapper error set g_fused_abort
    * DIAGNOSIS: the p73 fused prologue's ConvRot = radix-2 butterfly != dense ESIMD radix-4 H4^d -> parity FAIL (see report)

p76_dit_perf_opt_cpp_anon_namespace.patch / p76_dit_perf_opt_hpp_anon_namespace.patch
  dit_perf_opt.cpp / .hpp (p73 tree unchanged kernels/wrappers): make the detail_kernels
  launch helpers internal linkage (anonymous namespace inside detail_kernels) to avoid
  ODR/type conflicts with other TUs that include the header (p6_dit.cpp). No kernel/math change.

p76_build_p10.sh  (samples/p76_fused_p10/tree/) : build libp10dit.so with
  p10_long_dit.cpp dit_perf_opt.cpp p11_attn_micro.cpp (xpu_i8_gemm.cpp is #included
  by p5_dit_run.cpp; do NOT compile it twice), icpx -fsycl -O3 -std=c++20 -fPIC -shared + dnnl 2026.1.
p76_run_cell.sh   (samples/p76_fused_p10/tree/) : p75_run_cell.sh copy with R=/tmp/xuan-xpu-p76, --name xuan_p76_<tag>.
