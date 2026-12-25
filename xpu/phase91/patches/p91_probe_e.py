#!/usr/bin/env python3
"""Phase-91 probe E (owner-approved CPU-side, host tensors only; ONE full
forward):
The spectral step's input is x_v (float32 noise), and the runner does
  x_v_low = interpolate(x_v[0].reshape(24*T,1,48,84), (32,56))   [float32]
  patchify(x_v_low) -> rows [.., 96]  (float32, ORDERed as patchify of the low grid)
  lib.embed(0, rows) -> ve_low
then after forward:
  raw_v_low = -unpatchify(vrows_low, T, 16, 28, 24)
  raw_v     = -interpolate(raw_v_low[0].reshape(24*T,1,16,28), (48,84))
For the AUDIO side, model_step_spectral computes
  arows = pack_audio(x_a*carry).numpy(); ae = lib.embed(1, torch.from_numpy(arows))
  ...        
  raw_a = -unpack_audio(arows_OUT)
  out_a = carry_term + coef * raw_a
while model_step computes the same with embed_packed().

Compare, at the SAME full-S step, the full-res model_step and a 'spectral step
but at full S' variant (swap only the I/O implementation): patchify ->
embed -> forward -> unpack with the SAME x_v, sigma, tables: the RUNNER's
own code path (embed_packed) must give the same output as the literal
implementation inside model_step_spectral for an S'=S state.  We exercise the
input side rows ordering / dtype with lib.embed(0) and compare rows-level
outputs.

usage: python3 p91_probe_e.py [/tmp/xuan-xpu-p91]
"""
import sys, os, time, json
import numpy as np, torch
import torch.nn.functional as F
R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p91"
sys.path.insert(0, R + "/work/xpu/phase11"); sys.path.insert(0, R + "/work/xpu/phase6")
import p6_layout as L
import importlib.util as u
spec = u.spec_from_file_location("p11", R + "/work/xpu/phase11/p11_run.py")
p11 = u.module_from_spec(spec); spec.loader.exec_module(p11)
os.environ.setdefault("P10_VSCALE", "0.000244140625")
latent_t, lat_h, lat_w = 37, 48, 84

# --- E1: the input-side down/up-sample on the real latent (pure torch, no lib): shapes & dtype
gen = torch.Generator("cpu").manual_seed(4242)
x_v = torch.randn((1, 24, latent_t, lat_h, lat_w), generator=gen, dtype=torch.float32)
x_v_low = F.interpolate(x_v[0].reshape(24 * latent_t, 1, lat_h, lat_w), size=(32, 56), mode="bilinear", align_corners=False).reshape(1, 24, latent_t, 32, 56)
rows_low = p11.patchify_video(x_v_low).contiguous().numpy()
print("E1 x_v_low", tuple(x_v_low.shape), "rows_low", rows_low.shape, rows_low.dtype, "finite", bool(np.isfinite(rows_low).all()))
raw_low = -p11.unpatchify_video(torch.zeros((latent_t * 16 * 28, 96), dtype=torch.float32), latent_t, 16, 28, 24)
print("E1 raw_low (unpatchify of zero rows)", tuple(raw_low.shape), raw_low.dtype)
raw_back = F.interpolate(raw_low[0].reshape(24 * latent_t, 1, 32, 56), size=(lat_h, lat_w), mode="bilinear", align_corners=False).reshape(1, 24, latent_t, lat_h, lat_w).to(raw_low.dtype)
print("E1 upsample back", tuple(raw_back.shape), raw_back.dtype, "finite", bool(torch.isfinite(raw_back).all()))
# numerical check: bilinear upsample-down-up of a smooth field; and what the sketch's path does to a constant field (should be preserved)
cst = torch.full((1, 24, latent_t, lat_h, lat_w), 0.25)
c_low = F.interpolate(cst[0].reshape(24 * latent_t, 1, lat_h, lat_w), size=(32, 56), mode="bilinear", align_corners=False)
c_back = F.interpolate(c_low, size=(lat_h, lat_w), mode="bilinear", align_corners=False)
print("E1 constant preserved by down/up:", float((c_back - 0.25).abs().max()))

# --- E2: embed rows ordering equivalence: embed(0, patchify(x_v)) vs embed(0, patchify(x_v_low)) -- both via lib (CPU)
lib = p11.P10Lib(R + "/build/libp10dit.so")
t0 = time.time(); lib.open(p11.CKPT, 50, True); print(f"open {time.time()-t0:.2f} s", flush=True)
rows_full = p11.patchify_video(x_v).contiguous().numpy()
ve_full, m1 = lib.embed(0, torch.from_numpy(rows_full), torch.bfloat16)
ve_low, m2 = lib.embed(0, torch.from_numpy(rows_low), torch.bfloat16)
print("E2 embed(0) rows full", tuple(ve_full.shape), "low", tuple(ve_low.shape),
      "finite", bool(torch.isfinite(ve_full.float()).all()), bool(torch.isfinite(ve_low.float()).all()))
# check that the low-grid patchify rows are a blended version of the full rows: not equal but correlated (sanity that the row ordering is the same t,h,w order)
a = ve_full.float().flatten()[:1000].numpy(); b = ve_low.float().flatten()[:1000].numpy()
print("E2 first-1000 corr", float(np.corrcoef(a, b)[0, 1]))
# --- E3: forward at full S with the FULL-res rows vs. the 'spectral at full S' alternative:
# the ONLY difference would be the lower-res rows; can't compare against the runner's real output here.
# Instead verify: p10_embed_batch(0) accepts the float32 numpy rows (torch.from_numpy) of the low grid; the
# dtype and row count are those the runner sends (int/float check)
print("E3 rows_low dtype", rows_low.dtype, "shape", rows_low.shape, "contig", rows_low.flags['C_CONTIGUOUS'])
lib.lib.p10_close(lib.h)
print("PROBE-E DONE", flush=True)
