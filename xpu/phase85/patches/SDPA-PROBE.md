# SDPA-PROBE — the conditional decode-interval lever (ROII #4): probe FIRST, patch second

Purpose: decide whether the 55.5 s decode has an addressable attention-backend problem on
torch 2.15+xpu (owner venv), WITHOUT touching the vendor tree. Two-step: (1) one profiling gated run
answers "which SDPA kernel runs and what does attention cost"; (2) only if the answer is the
math/materialized kernel, enable a flash/efficient SDPA toggle and A/B it.

## Step 1 — probe (one gated run, P84-B)

Runner-level, env-gated, no vendor edit: wrap ONE temporal chunk of the decode in
`torch.profiler.profile(activities=[CPU, XPU])`. Two options, in preference order:

(a) Preferred (no vendor edit at all): profile the WHOLE decode once with a 1-chunk latent input
(`--latents-pt` trimmed to `video_latent[:, :, :7]` — 7 latents = exactly one temporal chunk) so the
profile covers 28 tiles / 8 group-forwards. Cheap (~8 s GPU), representative (same shapes).

(b) Fallback: `torch.profiler` with `schedule(wait=1, warmup=1, active=1)` around the full decode —
heavier export, same information.

What to extract from the profiler table (export_chrome_trace or key_averages):
1. `aten::_scaled_dot_product_flash_attention*` vs `aten::_scaled_dot_product_efficient_attention*`
   vs plain `aten::matmul + aten::mul + aten::softmax` (or `_scaled_dot_product_attention`) —
   **materialized math** is the smoking gun for the seq² score traffic estimate in
   NOTES-M14-VENDOR-PATH.md §2 (36 blocks × 196 tiles × ~0.6–0.8 GB scores ≈ 4–6 TB).
2. int8/convrot dequant share: look for per-linear `aten::dequantize`/weight-cast kernels before the
   big GEMMs (feeds ROII #6).
3. GEMM shapes and achieved time: `M=7188 (4×1797)` linears — share of wall.
4. Op-dispatch density: count of kernel launches vs total GPU busy (feeds the "is it launch-bound?"
   question; xpu-smi says bandwidth-saturated, so this is expected to be low).

Decision rule: if flash/efficient is ALREADY selected → #4 is dead, and the remaining decode levers
are #5/#6 only; the ≤48–54 s target needs the Phase-85 streaming-mux + accepting ~55 s decode
(report honestly to the roadmap). If math/materialized → go to Step 2.

## Step 2 — toggle A/B (one gated run, only after a positive probe)

Mechanics (runner-level, no vendor edit): wrap the decode call in p11_run.py:

```python
# P11_VAE_SDP_FLASH=1 (draft): force flash/efficient SDPA backends for the VAE decode region.
if os.environ.get("P11_VAE_SDP_FLASH") == "1":
    from torch.nn.attention import sdpa_kernel, SDPBackend
    _sdp_ctx = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
else:
    _sdp_ctx = None
...
    with torch.no_grad():
        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)
        if _sdp_ctx is not None:
            with _sdp_ctx:
                frames = vvae.decode(vlat)
        else:
            frames = vvae.decode(vlat)
```

Caveats to verify in the probe before trusting the toggle:
- torch 2.15+xpu must actually support the FLASH/EFFICIENT backends on this device (probe Step 1
  tells us what runs today; a 10-line standalone check on a 1797-seq SDPA shape settles availability
  in seconds, CPU-only harness not possible — needs the B70, fold it into the same gated run).
- `comfy.ldm.modules.attention.optimized_attention` may apply its own backend selection
  (comfy's attention-mode flags); if it overrides the context, the fallback is to set comfy's
  attention-mode env/flag instead (public comfy has `--use-*` attention flags by version) — decide
  from the probe's kernel names, do not guess.

Parity gate for the toggle (mandatory, in this order):
1. Same latents (a211c114…) → frames vs **p83 default frames** (`/tmp/xuan-xpu-p83/runs/p83_vae_default_124f/out/frames_uint8.npy`,
   the byte-exact default-path anchor): expect relL2 ≲ 2e-3, cos ≥ 0.9999 (flash-vs-math reordering
   only), finite everywhere, range [0,1].
2. The Phase-50 gold procedure (relL2 ≤ 0.0387 / cos ≥ 0.9994 vs gold) as the outer gate — p83's
   frames are a same-path anchor, not a gold replacement.
3. VRAM + wall recorded from the same gate/monitor pattern; expect decode −5–15 s IF the traffic
   model holds, VRAM flat-to-lower (flash does not materialize scores).

Failure handling: any gate failure → toggle stays default-OFF, report, no retry (Phase-83 rules).

## Compliance

No new custom kernels (torch-provided attention backends only) → single in-order queue preserved,
WI/SLM limits are torch-internal; VRAM < 28 GiB maintained (flash uses less than math).
