# Benchmark plan — XPU Qwen3-VL text encoder

Run on B70 (Arc Pro B70 32GB, oneAPI 2026.2). Compare against ComfyUI/torch TE
(owner venv, read-only) as gold.

## Configs
- Seq lengths: 256 / 1024 / 2048 / 4096 / 6144 tokens
- Layers: full 50 (MiniMax-H3 truncation)
- Dtypes: bf16 residual stream + int8 ConvRot activations (default)

## Metrics
- Wall time per forward (ms) and per layer (ms)
- VRAM peak (plan_device_bytes estimate vs actual; B70 32 GB, Stage A budget < 29 GiB)
- relL2 vs ComfyUI gold hidden states per layer (target ≤ 3e-3) and full output (≤ 2e-3)
- per-op parity: rmsnorm, qk_rmsnorm+mrope, attn, swiglu, gemm each ≤ 3e-3

## Acceptance
- Hidden output relL2 vs gold ≤ 2e-3 (text encoder only; audio/video untouched)
- No weight overcommit; single device copy of weights
- Single kernel ≤ 98,304 work-items

## Procedure
1. Baseline: time ComfyUI TE at the seq lengths (3 repeats).
2. Build the prototype, run same shapes, record metrics.
3. Sweep convrot_groupsize (64 vs 256) and tiling for perf/quality knee.
4. If relL2 ≤ 2e-3 and forward time acceptable, integrate behind the TE dispatcher;
   keep ComfyUI fallback.
5. Build XMX fast path (`-DXPU_USE_XMX_KERNELS`, xpu-xmx-kernels sibling), run
   same shapes with `cfg.use_xmx = true`, record:
   - XMX int8 GEMM (`gemm_int8_bf16_out`) time vs scalar GEMM time (expect ≥ 2x speedup on B70)
   - XMX bf16 GEMM (`gemm_convrot_int8_bf16_out`) time vs scalar GEMM time
   - XMX RMSNorm+RoPE time vs scalar RMSNorm time
   - XMX SwiGLU time vs scalar SwiGLU time
   - XMX relL2 vs scalar relL2 (should match within numerical noise)
   - XMX VRAM peak vs scalar (should be equal or lower)
6. If XMX fails or relL2 > 2e-3, dispatcher transparently falls back to scalar.

## Acceptance
- Hidden output relL2 vs gold ≤ 2e-3 (text encoder only; audio/video untouched)
- No weight overcommit; single device copy of weights
- Single kernel ≤ 98,304 work-items
- XMX fast path: relL2 vs scalar within numerical noise (< 1e-3), zero NaN

---

# phase 37 fast-path benchmark plan (addendum)

Preconditions (in order): `tests/run_tests.sh` green (host) →
`bins/xmx_inspec_probe` PASS (B70, gated, in-spec tiles only). Then the parity
matrix of NOTES-IMPL.md §9.3 at S=7/16/30 (max-seq 256, real weights):

| mode | relL2 gate vs gold | expected | note |
|---|---|---|---|
| scalar / ilp (rebuild w/o macro) | ≤ 5e-3 | 8.3e-6 / 7.4e-6 | regression vs Phase 36 |
| i8scalar | record | κ·2.6e-3 | κ measurement, no XMX risk |
| xmxi8 | record; ≈ i8scalar | κ·2.6e-3 | int8 joint_matrix vs its scalar twin |
| xmxbf16 | **≤ 5e-3 hard gate** | κ·1.3e-3 | if > 5e-3: record, keep mode off |

Performance (TE_PROFILE=1, S=7 warm): gemm bucket vs 0.783 s (ilp); the
xmxbf16 mirror-convert kernels bill to the same bucket (their overhead
~0.15–0.25 s/encode is the documented price of keeping weights int8).

VRAM: plan +598 MiB at all S (bf16 mirrors 250 MiB + act mirror 300 MiB @6144
+ 48 MiB acc scratch), reserved in every mode; xpu-smi peaks expected plan
+0.3–0.7 GiB. Weights still copied once (mirrors are per-GEMM scratch).

Safety: reset/oops/zombie counters unchanged (27→27, 6→6, 0) on every gated
run; any device exception → STOP, do not try other tiles (Phase 36 §8).
Long-seq sanity S=512/1024 finite-only (no gold), as in Phase 36 §6.
