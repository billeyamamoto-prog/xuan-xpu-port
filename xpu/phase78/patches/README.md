# Phase 78 patches — radix-4 inner m loop + bf16_round RoPE/V + Option A bf16 fc1 (p78 tree)

Base: the built p77 module `samples/p77_fused_radix4/tree/dit_perf_opt_p77_rope_intermediate_built.cpp`
(md5 `6bbb284b32d54f156cd26f3ae0dbee59`) and the unchanged p76/p77 integration
`samples/p76_fused_p10/tree/p10_long_dit.cpp` (md5 `34ba5c93320f36aca67273326d1479c4`).
`dit_perf_opt.hpp` (`e50d9d3d9b5d97cb3b5848506920c46f`) unchanged.

| file | base -> target (md5) | lines | meaning |
|---|---|---|---|
| `p78_dit_perf_opt_reconcile.patch` | `6bbb284b...` -> `e48882cfeb96490f3133ee6c75900805` | 379 | **bot-2 Phase 78 reconcile into the p77 tree**: (a) `bf16_round()` helper (f32 -> bf16 round-half-up at bit 16) added; (b) host `radix4_convrot_f32` and the **7 device lane-0 scalar ConvRot sites** (`p71_butterfly_wg` already had it in p77) get the **inner `m` loop** (`nquads = (gn/(4*stride))*stride; b=(q/stride)*4*stride; m=q%stride; i0=b+m`) — matches the ESIMD `radix4_stage` `select<Stride,1>` semantics; (c) serial + parallel (`P71_OPT_PAR=1`) QK RMSNorm+RoPE paths now use `bf16_round` for norm output / cos / sin / `x*c` product / **rope output before the f16 store** / V pre-scale (p79 "rope_bf16out_pending" candidate folded in). Everything else (p77 radix-4 WG-parallel butterfly, p76 integration, p73 warm, p69 caps, p71 WG-parallel, fast epilogue/compact, quant contract `max(row_max/127,1e-30)`) is preserved byte-for-byte. |
| `p78_p10_long_dit_optionA_fc1.patch` | `34ba5c93...` -> `ba2b101d7614619321917a1f587141fa` | 47 | **Option A (item 272)**: p10 `p10_block`'s fused config builder now sets `c.f32_fc1_output` from env `P10_FUSED_FC1_F32` (default 0 => **bf16 fc1 output** = `xpu_i8_gemm_bf16` + bf16in epilogue = dense fc1 dtype; `=1` restores the old p67 f32 fc1 for A/B). Logs `[p10][fused-config] f32_fc1_output=0 (...)`. Dense validated path / fused toggles default-off untouched; `p10_dense_mlp_pass` reference unchanged. |
| `p78_dit_perf_opt_p76_to_p78_all.patch` | `ee7b38f1...` -> `e48882cf...` | 601 | cumulative p76 -> p78 diff of `dit_perf_opt.cpp` (p77 radix-4 + rope + p78 inner-m/bf16_round). |

Build: `p78_build_p10.sh` on `/tmp/xuan-xpu-p78` (copy of the p77 tree) -> `libp10dit.so`
md5 `c3303bcaaf765e2c227e53c16e79d412`, rc=0, 0 errors, 4 warnings (same 2 known p75-original
warnings x2: `'main' macro redefined` p6_dit.cpp:47, `tautological compare`
p10_long_dit.cpp:692).  p77 lib kept as `build/libp10dit_p77.so.bak` (`e2da218a...`).

Tiny gate (ONE GPU run, tag `p78_gate_bf16fc1`; env identical to p77 gate +
`P10_FUSED_FC1_F32` unset): rc=0, wall 10.82 s, GATE PASS (resets 0->0, oops 0->0,
oom 0->0, zombies 0->0, healthy 3->3, VRAM peak 20,833 MiB, host avail min 28,724 MiB,
power peak 130 W, core/mem temp peak 45/46 C).  Result:
- `[p10][fused-kv-gate] FAIL k_relL2=3.451051e-03 k_maxabs=6.250000e-02 k_mismatch=300539
  v_relL2=2.069456e-04 v_maxabs=3.906250e-03 v_mismatch=4394 pad_mismatch=0 n=917504`
- `[p10][fused-mlp-gate] PASS delta_relL2=6.300955e-04 delta_maxabs=1.0 mismatch=22976
  n=688128 nonfinite 0/0`
- `[p10][fused-config] f32_fc1_output=0 (P10_FUSED_FC1_F32=0; Option A default bf16 fc1)` (Option A effective)
- fail-closed: `[p10] fused KV/MLP disabled for this process after a parity failure` x57

=> MLP delta PASS via Option A (6.133860e-03 -> 6.300955e-04, 9.7x better); KV v unchanged
PASS (2.069456e-04); **KV k still FAIL** (3.451051e-03 > 3e-3 tolerance, slightly worse than
the p77 number 3.242595e-03).  Per the rules the phase stopped: NO 1-step, NO 8-step,
NO R=8192, NO retry (1 GPU run total).

CPU parity (pure Python, `samples/p78_fused_bf16/logs/cpu_parity_check.txt`): scalar radix-4
**with** the inner m loop == ESIMD `radix4_stage` relL2 0.0 / maxabs 0.0 for group 4/16/64/256
and K=5376 (21 groups) — the bot-2 inner-m port is exact.

Notes / static analysis (see `XPU_PORT_PHASE78.md` §4):
- `bf16_round` is round-half-up; the validated dense p5 rope uses the SYCL bf16 constructor =
  round-to-nearest-even.  CPU simulation: RNE everywhere + output rounding == dense exactly
  (relL2 0.0); the p78 half-up version ~4.4e-4; the p77 arithmetic (RNE intermediates, no
  output rounding) ~1.47e-3.  So half-up alone does not explain the k regression
  (mismatch count dropped 530614 -> 300539, maxabs rose 0.046875 -> 0.0625 — the error
  distribution changed); needs a device-side dump/IR check to localise, which was not run
  (GPU allowance used by the one gate).
- No change to: fused toggles default off, validated dense p10 path, fail-closed logic,
  launch caps (<=98,304 WI), SLM (<=131,072 B), event/queue ordering, device pointer /
  workspace layout.  Nothing committed.
