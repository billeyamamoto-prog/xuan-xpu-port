#!/usr/bin/env python3
"""Phase-91 CPU-only probe (NO GPU kernel, no torch.xpu tensor): does the closed
sidecar libp10dit.so (p90 lib md5 7451dda5...) accept a runtime p10_reset(S')
to a reduced sequence length and then p10_reset back to S, with embed(0/1),
upload, forward at S'=17020 and then at full S=37740 on CPU tensors?
This mirrors what the p91 spectral runner does on the device (p10_reset(S')
~20-40 ms re-allocates ws; the lib then runs the new GEMM shapes).  It loads
the 18.5 GiB DiT weights on the HOST (one p10_open, ~20-60 s, host RAM
headroom) but allocates NO XPU tensor and launches NO kernel: lib.forward is
offered CPU pointers; the sidecar is a CPU library (oneDNN/SYCL CPU) in this
pipeline -- if it needs device pointers it will fail cleanly (fail-closed).
Everything after the main-lib call is read-only; the tree files are not
modified.
usage: python3 p91_cpu_so_reset_probe.py [/tmp/xuan-xpu-p91]
"""
import sys, os, time, ctypes
import numpy as np, torch

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p91"
sys.path.insert(0, R + "/work/xpu/phase11"); sys.path.insert(0, R + "/work/xpu/phase6")
import p6_layout as L
import importlib.util as u
spec = u.spec_from_file_location("p11", R + "/work/xpu/phase11/p11_run.py")
# do not execute main; load module-level helpers only (p11_run imports torch and p8 helpers)
p11 = u.module_from_spec(spec); spec.loader.exec_module(p11)

ckpt = p11.CKPT
Ltext, latent_t, audio_t, lat_h, lat_w = 30, 37, 207, 48, 84
layout = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t)
S = layout.seq_len
from safetensors import safe_open
with safe_open(ckpt, framework="pt", device="cpu") as f:
    inv_freq = f.get_tensor("rope.inv_freq").float()
lib = p11.P10Lib(R + "/build/libp10dit.so")
t0 = time.time(); lib.open(ckpt, 50, True); print("open", round(time.time() - t0, 2), "s", flush=True)
# full-res tables
cs = L.rope_cos_sin(layout.position_ids, inv_freq)
cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
tcos, tsin = L.rope_cos_sin_text(Ltext, inv_freq)
lib.text_rope(tcos.contiguous().numpy().astype(np.float32), tsin.contiguous().numpy().astype(np.float32))
# text_emb (refiner) once
te = torch.randn((Ltext, 5120), dtype=torch.bfloat16) * 0.02
text_emb, ms = lib.embed(2, te, torch.bfloat16)
print("text refiner", round(ms, 1), "ms", flush=True)

def run_at(lay, hl, wl, tag):
    t0 = time.time(); lib.reset(lay.seq_len, 1, 0); dt = time.time() - t0
    mi = lib.mem_info()
    cs_l = L.rope_cos_sin(lay.position_ids, inv_freq)
    c_l = cs_l[0].contiguous().numpy().astype(np.float32); s_l = cs_l[1].contiguous().numpy().astype(np.float32)
    seg_of = {k: (a, b) for a, b, k in lay.segments}
    va, vb = seg_of["video"]; aa, ab = seg_of["audio"]; ta, tb = seg_of["text"]
    # tiny deterministic rows for the patch projections
    nv = lay.seq_len  # just use the layout's video token count for the embed probe
    nvv = vb - va
    print(f"[{tag}] reset S'={lay.seq_len} in {dt*1000:.1f} ms mem_mib={[round(x/2**20,1) for x in mi]}", flush=True)
    vrows = torch.zeros((nvv, 96), dtype=torch.float32)
    ve, msv = lib.embed(0, vrows, torch.bfloat16) if True else (None, 0)
    print(f"[{tag}] embed(0, {nvv} rows) ok n={tuple(ve.shape)} finite={bool(torch.isfinite(ve.float()).all())}", flush=True)
    ar = torch.zeros((ab - aa, 32), dtype=torch.float32)
    ae, msa = lib.embed(1, ar, torch.bfloat16)
    x = torch.zeros((lay.seq_len, 5376), dtype=torch.bfloat16)
    x[ta:tb] = text_emb; x[aa:ab] = ae; x[va:vb] = ve
    segs = []
    for a, b, kind in lay.segments:
        base = 0
        segs.append((a, b, base + p11.SEG_TAG[kind]))
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    tvals = np.asarray([0.0], dtype=np.float32)
    t0 = time.time(); lib.upload(x, seg_np, 1, tvals, c_l, s_l)  # M=1 rows used in reset; print(f"[{tag}] upload ok {round((time.time()-t0)*1000,1)} ms", flush=True)
    t0 = time.time()
    v, a, mblk, mfin, mattn, mkv, mmlp = lib.forward(list(range(va, vb)), list(range(aa, ab)))
    print(f"[{tag}] forward ok in {round(time.time()-t0,2)} s: blk={mblk:.1f} fin={mfin:.1f} attn={mattn:.1f} kv={mkv:.1f} mlp={mmlp:.1f}", flush=True)
    return v, a

# 1) full S once (the validated path's shape)
run_at(layout, lat_h, lat_w, "full")
# 2) reduced 2/3 grid (S'=17020) -- the spectral on path
hl, wl = 32, 56
lay_low = L.PackedLayout(Ltext, latent_t, hl, wl, audio_t)
run_at(lay_low, hl, wl, "on")
# 3) back to full S (the switch-back step) -- the spectral on path's step 2
run_at(layout, lat_h, lat_w, "full-again")
print("PROBE: OK (S -> S'=17020 -> S accepted by the closed sidecar on CPU)", flush=True)
