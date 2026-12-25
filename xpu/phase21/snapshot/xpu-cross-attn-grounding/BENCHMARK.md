# Benchmark / verification plan — xpu-cross-attn-grounding

Run host unit tests (compile/run anywhere, no B70):

```bash
./xpu_cross_attn_grounding_test
```

## Host unit tests (C++20)

| Test | What it checks |
|------|----------------|
| configure / plan_device_bytes | valid config accepted; byte estimate covers output + KV cache |
| configure rejects invalid dims | `num_heads * head_dim != hidden_size` rejected |
| cross_attend vs host reference | relL2 < 1e-4 vs scalar online softmax reference |
| KV cache store | cached K/V match source; `kv_cached()` true |
| release | `is_staged()` false after `release()` |

## B70 device tests (declared, skipped off-B70)

### Configs
- Cross-attention: S=256/1024/4096, S_ref=64/256/1024, hidden=5376, num_heads=56, head_dim=96
- Reference latent from VAE encode: [S_ref, 5376]

### Metrics (vs ComfyUI grounding gold)
| Metric | Target |
|--------|--------|
| Cross-attn out relL2 vs gold | ≤ 3e-3 |
| KV sharing relL2 vs recomputed self-attn | < 1e-3 (within numerical noise) |
| Zero NaN/Inf | none |
| Wall time per cross-attend (ms) | B70 benchmark (TBD) |
| VRAM peak vs budget | < budget, no overcommit |

### Safety-rule checks
- `plan_device_bytes()` checked before allocation; no overcommit
- Single kernel launch ≤ 98,304 work-items (SYCL profiler)
- Device pointers only in kernels (no host pointers)
- Q/K/V pointers borrowed from TE/VAE encode (no weight staging in this module)

## Acceptance
- All host unit tests pass.
- B70 device tests meet relL2 / no-overcommit when ported.
- Cross-attention integrates with TE (Q) and VAE encode (K/V) without modifying existing xpu/ paths.
