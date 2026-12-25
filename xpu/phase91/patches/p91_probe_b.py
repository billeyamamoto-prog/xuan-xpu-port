#!/usr/bin/env python3
"""Phase-91 probe B (owner-approved CPU-side, host tensors only): the S-prime
upload tables.  The closed sidecar is a CPU library; a forward is bit-exact
and costs 7.6 s at S'=17020 / 25.2 s at S=37740.

What varies: the tables handed to p10_upload (cos/sin, tvals, seg rows).
B1: baseline: full S, full-res tables -> reference outputs.
B2: S'=17020 with the S'-layout tables (the sketch's 2b state) -> check finite.
B3: S'=17020 with a full-res table TRUNCATED to S' rows (wrong row mapping) -> if finite but far from B2, and different from B1 rows, the lib is not reading the tables as the full layout; if NaN -> table mismatch hypothesis.
B4: the S-prime state table row mapping: check cos/sin row alignment: for S' layout, text/audio offsets and lengths equal the full layout's (text [0,30), audio [30,444)) and the tables are S'-length. Print segments and table shapes.
B5: the "is S-prime accepted at all" check: S'=17020 upload with the full-S-equivalent first rows? (not a real packing) -> only to see finite/infinite boundary.

Concrete bug hypothesis tested in B3/B5: if the sidecar's S-prime path reads table rows by the full-S offsets (e.g. caching S in the text rope or something), S' uploads produce garbage -> relL2 1.1.
usage: python3 p91_probe_b.py [/tmp/xuan-xpu-p91]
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
full = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t)
S = full.seq_len
low = L.PackedLayout(Ltext, latent_t, 32, 56, audio_t)
Sp = low.seq_len
print("full segments:", full.segments[:4], "...", full.segments[-2:], "S", S)
print("low  segments:", low.segments[:4], "...", low.segments[-2:], "S'", Sp)
with safe_open(p11.CKPT, framework="pt", device="cpu") as f:
    inv_freq = f.get_tensor("rope.inv_freq").float()
csf, snf = L.rope_cos_sin(full.position_ids, inv_freq)
cso, sno = L.rope_cos_sin(low.position_ids, inv_freq)
cosf_full = csf.contiguous().numpy().astype(np.float32); sinf_full = snf.contiguous().numpy().astype(np.float32)
cosf_low = cso.contiguous().numpy().astype(np.float32); sinf_low = sno.contiguous().numpy().astype(np.float32)
tcos, tsin = L.rope_cos_sin_text(Ltext, inv_freq)

# check row alignment (text/audio offsets/lengths identical between full and low)
sg_full = {k: (a, b) for a, b, k in full.segments}; sg_low = {k: (a, b) for a, b, k in low.segments}
print("text full/low:", sg_full["text"], sg_low["text"], "audio full/low:", sg_full["audio"], sg_low["audio"],
      "video full/low:", sg_full["video"], sg_low["video"])
print("table rows: full", cosf_full.shape, "low", cosf_low.shape)
print("first 30 rows text cos equal:", bool(np.array_equal(cosf_full[:30], cosf_low[:30])),
      "audio rows 30..444 cos equal:", bool(np.array_equal(cosf_full[30:444], cosf_low[30:444])),
      "audio sin equal:", bool(np.array_equal(sinf_full[30:444], sinf_low[30:444])))
print("video row 444 full vs low:", cosf_full[444, :4], cosf_low[444, :4])
print("low row-cos finite:", bool(np.isfinite(cosf_low).all()), "sin finite:", bool(np.isfinite(sinf_low).all()))

lib = p11.P10Lib(R + "/build/libp10dit.so")
t0 = time.time(); lib.open(p11.CKPT, 50, True); print(f"open {time.time()-t0:.2f} s", flush=True)
lib.text_rope(tcos.contiguous().numpy().astype(np.float32), tsin.contiguous().numpy().astype(np.float32))
te = torch.randn((Ltext, 5120), dtype=torch.bfloat16)
text_emb, ms = lib.embed(2, te, torch.bfloat16)
print(f"text refiner {ms:.1f} ms", flush=True)


def make_x(lay, seg_of, M_FIXED=2):
    gen = torch.Generator("cpu").manual_seed(7)
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    x = torch.zeros((lay.seq_len, 5376), dtype=torch.bfloat16)
    x[ta:tb] = text_emb
    ve, _ = lib.embed(0, torch.randn((vb - va, 96), generator=gen), torch.bfloat16)
    ae, _ = lib.embed(1, torch.randn((ab - aa, 32), generator=gen), torch.bfloat16)
    x[aa:ab] = ae; x[va:vb] = ve
    return x


def segs_runner(lay, ts_value, M=2):
    t_v = 1.0 - ts_value
    t_a = 1.0 - L.time_shift_sigma(ts_value, 12.0, 3.0)
    seg_t = {"text": t_v, "video": t_v, "audio": t_a, "cond": max(t_v, 0.999), "cond_audio": max(t_a, 1.0),
             "ref_img": max(t_v, 0.999), "ref_audio": max(t_a, 1.0)}
    used = {t_v, t_a} | {seg_t[kind] for _, _, kind in lay.segments}
    unique_t = sorted(set(round(v, 6) for v in used))
    if len(unique_t) < M:
        unique_t = unique_t + [unique_t[-1]] * (M - len(unique_t))
    t_row = {v: i for i, v in enumerate(unique_t)}
    rows = []
    for a, b, kind in lay.segments:
        base = t_row[round(seg_t[kind], 6)] * 3
        if kind == "text":
            tags = [1] * (b - a); rs = 0
            for i in range(1, b - a + 1):
                if i == b - a or tags[i] != tags[rs]:
                    rows.append((a + rs, a + i, base + int(tags[rs]))); rs = i
        else:
            rows.append((a, b, base + p11.SEG_TAG[kind]))
    return rows, unique_t


def run(tag, lay, cos_f, sin_f, seg_rows=None, M=2):
    sg = {k: (a, b) for a, b, k in lay.segments}
    x = make_x(lay, sg)
    if seg_rows is None:
        rows, unique_t = segs_runner(lay, 0.5, M)
    else:
        rows, unique_t = seg_rows
    seg_np = np.asarray([v for r in rows for v in r], dtype=np.int32)
    tvals = np.asarray(unique_t, dtype=np.float32)
    lib.reset(lay.seq_len, M, 0)
    t0 = time.time(); lib.upload(x, seg_np, M, tvals, cos_f, sin_f); tu = time.time() - t0
    t0 = time.time()
    va, vb = sg["video"]; aa, ab = sg["audio"]
    v, a, mblk, mfin, mattn, mkv, mmlp = lib.forward(list(range(va, vb)), list(range(aa, ab)))
    tf = time.time() - t0
    nf = int((~torch.isfinite(v)).sum())
    print(f"[{tag}] S={lay.seq_len} up {tu*1000:.0f}ms fwd {tf:.2f}s blk={mblk:.0f} attn={mattn:.0f} "
          f"nonfinite={nf}/{v.numel()} v_rms={float(v[torch.isfinite(v)].pow(2).mean().sqrt()) if nf < v.numel() else float('nan'):.6f} ", flush=True)
    return v, a


res = {}
v1, a1 = run("B1 full-S full tables", full, cosf_full, sinf_full)
v2, a2 = run("B2 S'=17020 S' tables", low, cosf_low, sinf_low)
# B3: S'=17020 but with the first Sp rows of the FULL-res tables (wrong rows for video: full video rows are at offsets 444.. with 24x42 grid layout of 37296 rows)
v3, a3 = run("B3 S'=17020 full-table-first-Sp (wrong-row control)", low, cosf_full[:Sp], sinf_full[:Sp])
# B4: S'=17020 with FULL tables but truncated/offset video rows remapped? not meaningful; skip.
# B5: full-S with the S'-layout tables padded to S rows (wrong-table control)
c5 = np.zeros_like(cosf_full); s5 = np.zeros_like(sinf_full)
c5[:Sp] = cosf_low; s5[:Sp] = sinf_low; c5[Sp:] = cosf_full[Sp:]; s5[Sp:] = sinf_full[Sp:]
v5, a5 = run("B5 full-S S'-first-Sp tables control", full, c5, s5)
lib.lib.p10_close(lib.h)

def rel(x, y):
    x = x.float(); y = y.float()
    return ((x - y).pow(2).sum().sqrt() / x.pow(2).sum().sqrt().clamp_min(1e-30)).item()

# quality of B2 finite output vs B1? different shapes so not directly comparable; report summary json only
out = {"note": "probe B: S-prime table transmission; see stdout for finite/rms details",
       "B1_full_nonfinite": int((~torch.isfinite(v1)).sum()), "B2_low_nonfinite": int((~torch.isfinite(v2)).sum()),
       "B3_low_fulltable_nonfinite": int((~torch.isfinite(v3)).sum()), "B5_full_lowtable_nonfinite": int((~torch.isfinite(v5)).sum()),
       "B5_vs_B1_rel": rel(v5, v1), "B1_vs_B2_na": None}
print(json.dumps(out, indent=1))
json.dump(out, open(R + "/runs/probe_b_tables.json", "w"), indent=1)
print("PROBE-B DONE", flush=True)
