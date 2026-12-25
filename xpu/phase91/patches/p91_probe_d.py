#!/usr/bin/env python3
"""Phase-91 probe D (owner-approved CPU-side, host tensors only; cheap):
the upload/forward path with the FULL tables for both encodings.

D1: clean full-S reset+upload(cos/sin full-res)+forward -> outputs V1 (reference).
D2: S'=17020 reset+upload with the first Sp rows of the FULL tables (wrong
    row-mapping control; only rows 0..444 text/audio + 444..17020 are full
    layout video rows in full-layout ORDER, not the reduced 32x56 grid's order)
D3: S'=17020 upload with FULL-row-compatible tables?  Not meaningful.
D3: back to S with full tables -> must equal D1 bit-for-bit (A3 already).
D4: S'=17020 with the S' layout tables vs the full tables: compare the
    stacked first-444 rows (text/audio): in the low layout the audio positions
    are rebuilt with the reduced w_grid (audio positions depend on the video
    frame grid!) -> printed difference of audio rows 30..444.

Purpose: verify p10_reset(Sp)/upload/forward with S'-length tables is a
well-formed call (no OOB, no silent truncation): the sidecar's internal Sp
(=ceil64) buffers are S'-sized by design.  Print the aligned-row differences
to confirm the sketch's state table is built exactly like the runner's full
table (same construction from PackedLayout at the reduced dims).
usage: python3 p91_probe_d.py [/tmp/xuan-xpu-p91]
"""
import sys, os, time, json
import numpy as np, torch
R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p91"
sys.path.insert(0, R + "/work/xpu/phase11"); sys.path.insert(0, R + "/work/xpu/phase6")
import p6_layout as L
import importlib.util as u
spec = u.spec_from_file_location("p11", R + "/work/xpu/phase11/p11_run.py")
p11 = u.module_from_spec(spec); spec.loader.exec_module(p11)
from safetensors import safe_open
os.environ.setdefault("P10_VSCALE", "0.000244140625")
Ltext, latent_t, audio_t, lat_h, lat_w = 30, 37, 207, 48, 84
full = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t); S = full.seq_len
low = L.PackedLayout(Ltext, latent_t, 32, 56, audio_t); Sp = low.seq_len
with safe_open(p11.CKPT, framework="pt", device="cpu") as f:
    inv_freq = f.get_tensor("rope.inv_freq").float()
def tab(lay):
    c, s = L.rope_cos_sin(lay.position_ids, inv_freq)
    return c.contiguous().numpy().astype(np.float32), s.contiguous().numpy().astype(np.float32)
cf, sf = tab(full); cl, sl = tab(low)
print("full table", cf.shape, "low table", cl.shape)
# where do the text/audio rows differ between the full and low tables?
diffa = np.abs(cf[30:444] - cl[30:444]).max(); difft = np.abs(cf[:30] - cl[:30]).max()
print("text rows cos diff (full vs low):", float(difft), " audio rows cos diff:", float(diffa),
      " audio rows sin diff:", float(np.abs(sf[30:444] - sl[30:444]).max()))
print("audio pos j==0 row 30 vs video row 444 (same as full?) low:", float(np.abs(cf[444] - cl[444]).max()))
# explain: audio positions depend on w_grid (target_audio_w), which depends on the frame grid (32x56 vs 48x84)
print("NOTE: the audio position rows depend on the target w_grid -> low layout audio rows differ from the full layout's audio rows (expected; both are self-consistent PackedLayouts)")

lib = p11.P10Lib(R + "/build/libp10dit.so")
t0 = time.time(); lib.open(p11.CKPT, 50, True); print(f"open {time.time()-t0:.2f} s", flush=True)
tcos, tsin = L.rope_cos_sin_text(Ltext, inv_freq)
lib.text_rope(tcos.contiguous().numpy().astype(np.float32), tsin.contiguous().numpy().astype(np.float32))
gen = torch.Generator("cpu").manual_seed(11)
te = torch.randn((Ltext, 5120), dtype=torch.bfloat16, generator=gen)
text_emb, ms = lib.embed(2, te, torch.bfloat16)
print(f"text refiner {ms:.1f} ms", flush=True)

_CACHE = {}


def run(lay, c, s, tag, M=2):
    sg = {k: (a, b) for a, b, k in lay.segments}
    ta, tb = sg["text"]; aa, ab = sg["audio"]; va, vb = sg["video"]
    x = torch.zeros((lay.seq_len, 5376), dtype=torch.bfloat16)
    x[ta:tb] = text_emb
    key = (vb - va, ab - aa)
    if key not in _CACHE:
        _CACHE[key] = (torch.randn((vb - va, 96), generator=torch.Generator('cpu').manual_seed(99)), torch.randn((ab - aa, 32), generator=torch.Generator('cpu').manual_seed(98)))
    ve, _ = lib.embed(0, _CACHE[key][0], torch.bfloat16)
    ae, _ = lib.embed(1, _CACHE[key][1], torch.bfloat16)
    x[aa:ab] = ae; x[va:vb] = ve
    t_v = 0.5; t_a = 1.0 - L.time_shift_sigma(0.5, 12.0, 3.0)
    seg_t = {"text": t_v, "video": t_v, "audio": t_a}
    used = sorted(set(round(v, 6) for v in (t_v, t_a)))
    if len(used) < M: used = used + [used[-1]] * (M - len(used))
    t_row = {v: i for i, v in enumerate(used)}
    rows = []
    for a, b, kind in lay.segments:
        base = t_row[round(seg_t[kind], 6)] * 3
        if kind == "text":
            rows.append((a, b, base + 1))
        else:
            rows.append((a, b, base + p11.SEG_TAG[kind]))
    seg_np = np.asarray([v for r in rows for v in r], dtype=np.int32)
    tvals = np.asarray(used, dtype=np.float32)
    lib.reset(lay.seq_len, M, 0)
    t0 = time.time(); lib.upload(x, seg_np, M, tvals, c, s); tu = time.time() - t0
    t0 = time.time()
    v, a, mblk, mfin, mattn, mkv, mmlp = lib.forward(list(range(va, vb)), list(range(aa, ab)))
    tf = time.time() - t0
    nf = int((~torch.isfinite(v)).sum()) + int((~torch.isfinite(a)).sum())
    print(f"[{tag}] S={lay.seq_len} up {tu*1000:.0f}ms fwd {tf:.2f}s blk={mblk:.0f} attn={mattn:.0f} nonfinite={nf} ", flush=True)
    return v, a

v1, a1 = run(full, cf, sf, "D1 full-S full tables")
v2, a2 = run(low, cl, sl, "D2 S'=17020 S' tables")
v3, a3 = run(low, cf[:Sp].copy(), sf[:Sp].copy(), "D3 S'=17020 FULL-table-first-Sp (wrong rows control)")
v4, a4 = run(full, cf, sf, "D4 full-S full tables again (post round-trip)")
lib.lib.p10_close(lib.h)
def rel(x, y):
    x = x.float(); y = y.float()
    return float(((x - y).pow(2).sum().sqrt() / x.pow(2).sum().sqrt().clamp_min(1e-30)).item())
print("D1 vs D4 video bit-equal:", bool(torch.equal(v1, v4)), "audio bit-equal:", bool(torch.equal(a1, a4)), " relL2(video):", rel(v1, v4))
out = {"D2_nonfinite": int((~torch.isfinite(v2)).sum()), "D3_nonfinite": int((~torch.isfinite(v3)).sum()),
       "D1_D4_video_bitequal": bool(torch.equal(v1, v4)), "D1_D4_audio_bitequal": bool(torch.equal(a1, a4)),
       "D2_vs_D3_rel": rel(v2, v3), "text_row_diff": float(difft), "audio_row_diff": float(diffa)}
print(json.dumps(out, indent=1))
json.dump(out, open(R + "/runs/probe_d_tables_full_roundtrip.json", "w"), indent=1)
print("PROBE-D DONE", flush=True)
