# Phase 77 patches — radix-4 ConvRot reconcile + rope arithmetic (p77 tree)

Base: `samples/p76_fused_p10/tree/dit_perf_opt.cpp` (md5 `ee7b38f19b270a723b9b7418ec062bf2`, p76 module)
and `samples/p76_fused_p10/tree/dit_perf_opt.hpp` (md5 `e50d9d3d9b5d97cb3b5848506920c46f`, unchanged in p77).
All patches are the diff of `dit_perf_opt.cpp` only (p10 integration `p10_long_dit.cpp` md5
`34ba5c93320f36aca67273326d1479c4` is **unchanged** from p76 — default-off path bit-identical).

| file | base -> target (md5) | lines | meaning |
|---|---|---|---|
| `p77_dit_perf_opt_radix4_reconcile.patch` | `ee7b38f1...` -> `f12af31a...` | 380 | **bot-2 radix-4 ConvRot reconcile** into the p76 tree: host `hadamard_convrot_f32` -> `radix4_convrot_f32` (H4^d, stride 1/4/16/64, 1/sqrt(G)); 7 lane-0 device ConvRot loops -> radix-4 H4^d form; `p71_butterfly_wg` (p71 WG-parallel helper) rewritten radix-4 **with the inner `m` loop**; quant contract `sc = row_max/127; if (sc < 1e-30f) sc = 1e-30f` (was `(row_max>0)? row_max/127 : 1.0f`) at 6 device sites + host `rowwise_quant_i8` (7 sites). |
| `p77_dit_perf_opt_rope_bf16_intermediate.patch` | `f12af31a...` -> `6bbb284b...` | 176 | **rope arithmetic** (coordinator (B) limit): `launch_qk_rmsnorm_rope_gather_tile` parallel (p71) and serial fallback paths now use the dense p13d vendor-matching bf16-intermediate arithmetic (norm output bf16, cos/sin bf16, `x*c` bf16, f32 add, f16 out) + host `ref_kv_projection` same order (previously f32-only). **Build `libp10dit.so` md5 `e2da218ac4cc28aa812efa6e6449b69a`; ran the one allowed extra tiny gate -> gate numbers IDENTICAL to radix-4-only (k 3.242595e-03, v 2.069456e-04, delta 6.133860e-03) - no measured effect.** |
| `p77_dit_perf_opt_rope_bf16out_pending.patch` | `6bbb284b...` -> `cbe5c6a2...` | 79 | **pending, NOT built / NOT run** (beyond the one allowed extra GPU run): also bf16-round the fused rope *output* before the f16 store (dense writes bf16 qkv then gather->f16), matching the dense extra bf16 rounding (~1.68e-3 relL2 by CPU simulation). Prepared as the Phase-78 candidate. |
| `p77_dit_perf_opt_all_built.patch` | `ee7b38f1...` -> `6bbb284b...` | 509 | cumulative diff of the built+run p77 module (radix-4 + rope intermediate arithmetic). |

Notes / findings (static + CPU, see `samples/p77_fused_radix4/logs/cpu_parity_check.txt`):
- bot-2's delivered **scalar** radix-4 loop (`for base in range(0,gn,4*stride): a=seg[base], b=seg[base+stride], ...`)
  is **NOT equivalent** to the dense ESIMD `radix4_stage` (which is a vector `select<Stride,1>` over
  `Stride` contiguous elements): the scalar loop touches only 1 element of every 4*stride block for
  stride>=4 (CPU relL2 0.981 vs ESIMD, cos 0.200). The reconciled **p71 WG-parallel helper**
  (`p71_butterfly_wg`, rewritten with an inner `m` loop over stride elements) is **exact**
  (CPU relL2 0.0, maxabs 0.0 vs ESIMD radix4_stage, single group and 21-group K=5376).
  With `P71_OPT_PAR=1` (the gate env) the WG-parallel path is the one used -> ConvRot is correct.
- The bot-2 scalar form (host `radix4_convrot_f32` + the 7 lane-0 serial device kernels) still needs the
  inner `m` loop fix before P71_OPT_PAR=0 (serial) use — not fixed in the built p77 module (only the
  WG-parallel path was the test path).
- No change to: toggles default off (`P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP`), p10 integration
  (`p10_long_dit.cpp` 34ba5c93...), p11_attn_micro.{cpp,hpp}, xpu_i8_gemm.cpp, `dit_perf_opt.hpp`
  e50d9d3d..., fail-closed logic, launch caps (<=98,304 WI), SLM (<=131,072 B), event/queue ordering,
  device-pointer/workspace layout.
