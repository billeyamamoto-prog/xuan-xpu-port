# Phase 79 patches — xuan → Intel XPU, item 279

Tree: `/tmp/xuan-xpu-p79` (cp -a of `/tmp/xuan-xpu-p78`; p78/p77/p76/p75 untouched; no commit).
Sources: `src_p79/dit_perf_opt_p79.cpp`, `src_p79/p10_long_dit_p79.cpp`; header `dit_perf_opt.hpp` is
the p78 header (`e50d9d3d…`) unchanged.

## Files

| patch | from → to | md5 (before → after) | size |
|---|---|---|---|
| `p79_dit_perf_opt_rne_floatcast.patch` | p78 `dit_perf_opt.cpp` → p79 `dit_perf_opt.cpp` | `e48882cfeb96490f3133ee6c75900805` → `a479952bd1da08df6b5c872227af62b9` | 362 lines, 8 hunks |
| `p79_p10_long_dit_kvdiag.patch` | p78 `p10_long_dit.cpp` → p79 `p10_long_dit.cpp` | `ba2b101d7614619321917a1f587141fa` → `ef906d29146247b0b3adb9c3d3725062` | 59 lines, 2 hunks |

## p79_dit_perf_opt_rne_floatcast.patch (semantics)

1. **`bf16_round` is now RNE** (round-to-nearest-even, matches the SYCL
   `sycl::ext::oneapi::bfloat16` conversion of the validated dense phase-13d path):
   `bits += 0x7FFF + ((bits >> 16) & 1); bits &= 0xFFFF0000;` — NaN/Inf pass through unchanged,
   f32 subnormals flush to ±0. Replaces the bot-2 Phase-78 half-up `bits + 0x8000`
   (CPU parity: RNE == RNE cast 0/4,000,000 random + 0/1,992,303 ties; rope k 0/512,000 mismatch
   vs p78 half-up 5,542 mismatch / relL2 4.49e-4).
2. **One shared dense rope output helper** `p10_dense_rope_out_f32(qv,kv,q1,k1,c,sn, ...)` —
   `qo=bf16(qp0+q1*(-sn))`, `qo2=bf16(qp1+qv*sn)` with `qp0=bf16(qv*c)` etc. — the *host
   reference* `ref_kv_projection` and the *device* serial + WG-parallel kernels all call it
   (the p78 host ref used `(float)(__hip_bfloat16)` casts while the device called the half-up
   helper — two formulas).
3. **`bf16_to_f16(x)`** helper = `(__hip_half)(float)x`; the device write path for the rope
   output / non-rotated dims / V pre-scale goes through it (same result as a direct
   `(__hip_half)` cast of the bf16 value).
4. **Root-cause fix (new in Phase 79): the bf16 arithmetic hazard.** In SYCL,
   `sycl::ext::oneapi::bfloat16 op float` returns **`bfloat16`** (the header's
   `operator*(const bfloat16&, const T&)` → `bfloat16{float(lhs) op float(rhs)}`), so the p78
   kernel line `qrow[d] * q_inv * static_cast<float>(qn[d])` performed **two bf16 roundings**
   (`bf16(bf16(k*rstd)*kn)`) instead of the dense f32 `(k*rstd)*nw` followed by one bf16 cast.
   All norm/rope/V multiply operands are now explicitly `static_cast<float>(...)`ed so the
   product is f32 and only `bf16_round` rounds (device dump proved this: p79 RNE-only gate
   k relL2 **3.189835e-03**; with the explicit float casts **1.071776e-03**; Python model
   `bf16(bf16(k*r)*kn)` reproduced the dump residual 7,013/229,376, float-cast model 0
   mismatches on the norm).
   Sites: WG-parallel qv0/kv0/q1/k1 + V (5 sites), serial qv/kv/q1/k1 + V (5 sites).
5. **PHASE79 diagnostic hook (default OFF, env `P10_FUSED_KV_DIAG=<dir>`)**: inside
   `launch_fused_kv_projection` the first tile's prologue quant rows / qscale / qkv GEMM rows
   (pre-rope) and the fused k/v rows + cos/sin are host-memcpy'd to `<dir>` for offline
   comparison with the dense reference (`p10_long_dit.cpp` gate). No kernels, no gate effect
   (gate numbers identical with/without the env: 3.189835e-03 both).

## p79_p10_long_dit_kvdiag.patch (diagnostic only, default OFF)

- `p10_dense_kv_pass` (env `P10_FUSED_KV_DIAG=<dir>`): dumps the dense prologue qi8/qscale,
  dense qkv GEMM rows (pre-rope) and dense post-rope qkv (chunk 0) for the intermediate
  comparison.
- `p10_fused_kv_gate` (env `P10_FUSED_KV_DIAG=<dir>`): dumps the validated dense reference
  dk/dv (rows [0,S)) before free.
- No change to the gating arithmetic: gate thresholds (3e-3), buffer sizes, launch caps
  (≤98,304 WI), SLM (≤131,072 B) and the default-off dense path are untouched.

## Not changed

`dit_perf_opt.hpp` (`e50d9d3d…`), `p11_attn_micro.*`, `xpu_i8_gemm.cpp`, `p6_dit.cpp`,
`p5_dit_run.cpp`, `fused_prologue_esimd.cpp`, `adaln_xpu.cpp`, all `attn_*` sources. No
batchnorm/ConvRot/radix-4/Option-A changes (p78 values kept). No commit.
