# xpu-cross-attn-grounding — DiT Grounding / Cross-Attention for Intel XPU

Cross-attention (CR) module: reference image latents (from VAE encode) as K/V, DiT
hidden states as Q, producing cross-attention output added to DiT hidden via residual.
Optionally shares K/V with DiT self-attention to avoid recomputation.

## What this provides
- `CrossAttnGroundingXpu`: configure → plan_device_bytes → stage → cross_attend → cache_kv_for_self_attn → release
- Online softmax cross-attention kernel (fp32 accumulation, ≤98,304 WI per launch)
- KV cache store for sharing with DiT self-attention
- Residual add kernel
- Host unit tests (relL2 vs scalar reference)

## Build status
**NOT compiled here** — this environment has no DPC++ compiler / Arc B70.
Host C++20 compiles standalone with `g++ -std=c++20`.

See BUILD.md for host + SYCL build instructions.

## Safety rules
- Kernels see device pointers only
- Q/K/V pointers borrowed from TE/VAE encode outputs (no weight staging in this module)
- Single kernel launch ≤ 98,304 work-items
- No weight overcommit (plan_device_bytes + VMM sub-allocation)
- Independent module (`xpu-cross-attn-grounding/` only); existing `xpu/` paths untouched

## Verification
Host unit tests (no B70 needed):

```bash
./xpu_cross_attn_grounding_test
```

On B70, build SYCL targets (BUILD.md) and run device tests vs ComfyUI grounding gold
(relL2 ≤ 3e-3).

## Version
xpu-cross-attn-grounding v1.0.0 (2026-12-23)
