#!/usr/bin/env python3
"""Phase-13b: attribution of the fp step0 velocity residual: run the fp 50-layer
path on (a) our own packed x, (b) our packed x with the text rows replaced by
the gold's text_emb, (c) the gold's packed_h.  This separates input-vs-chain
contributions.

(Reuses the p13b_forward_fp + p6 embed path on a single handle; the packed x is
uploaded, then p13b_forward_fp is called.  NOTE: p13b_forward_fp updates the
workspace x in place, so re-upload before each call.)

Usage: p13b_step0_attrib.py --lib ... --te-dir ... --refs-dir ... --gold-dir gold_all
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p13_run_helpers import (P6Lib, mod_segments_for, patchify_video, pack_audio,  # noqa: E402
                             unpatchify_video, HIDDEN, SHIFT_V, SHIFT_A,
                             VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP)
import p6_layout as L  # noqa: E402

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--layers", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Gp = a.gold_dir if a.gold_dir.endswith("/") else a.gold_dir + "/"
    Ltext = int(json.load(open(os.path.join(a.te_dir, "cond_meta.json")))["L"])
    tags = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    cond = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(Ltext, 5120)
    refs = torch.load(os.path.join(a.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
    frame_count, lt, at = L.temporal_shape(39)
    lat_h, lat_w = 48, 32
    layout = L.PackedLayout(Ltext, lt, lat_h, lat_w, at, refs=refs)
    S = layout.seq_len
    sda = P6Lib(a.lib)
    lib = sda.lib
    lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.p13b_open.restype = ctypes.c_int
    lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_forward_fp.restype = ctypes.c_int
    h = lib.p13b_open(CKPT.encode(), a.layers, 1)
    if h < 0:
        raise RuntimeError("p13b_open: " + sda.err())
    sda.h = h
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].contiguous().numpy().astype(np.float32)
    sinf = cs[1].contiguous().numpy().astype(np.float32)
    tc, ts = L.rope_cos_sin_text(Ltext, inv)
    tcos = tc.contiguous().numpy().astype(np.float32)
    tsin = ts.contiguous().numpy().astype(np.float32)
    sda.text_rope(tcos, tsin)
    ut, segs = mod_segments_for(layout, 1.0, text_tags=tags, M_FIXED=None)
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    tvals = torch.tensor(ut, dtype=torch.float32).numpy().astype(np.float32)
    sda.reset(S, len(ut))

    # ---- our packed x (same as p9_run): text refiner + ref rows + patch proj (noise at sigma=1) ----
    text_emb, _ = sda.embed(2, cond, torch.bfloat16)
    seg_of = {k: (b, c) for b, c, k in layout.segments}
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    # ref rows
    vid_parts, aud_parts = [], []
    for r in refs:
        if r.get("latent") is not None:
            rr = patchify_video(r["latent"]).float()
            g = torch.Generator("cpu").manual_seed(1)
            noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
            rr = VISUAL_COND_TIMESTEP * rr + (1.0 - VISUAL_COND_TIMESTEP) * noise
            vid_parts.append(rr)
        if r.get("audio_latent") is not None and int(r.get("ref_audio_t", 0)) > 0:
            aud_parts.append(pack_audio(r["audio_latent"]).float())
    ref_vid_emb, _ = sda.embed(0, torch.cat(vid_parts, dim=0).contiguous(), torch.bfloat16)
    ref_aud_emb, _ = sda.embed(1, torch.cat(aud_parts, dim=0).contiguous(), torch.bfloat16)
    ref_vid_segs = [(b, c) for b, c, k in layout.segments if k == "ref_img"]
    ref_aud_segs = [(b, c) for b, c, k in layout.segments if k == "ref_audio"]
    gen = torch.Generator("cpu").manual_seed(1)
    noise_v = torch.randn((1, 24, lt, lat_h, lat_w), generator=gen, dtype=torch.float32)
    noise_a = torch.randn((1, 32, 2, at), generator=gen, dtype=torch.float32)
    ve, _ = sda.embed(0, patchify_video(noise_v).contiguous(), torch.bfloat16)
    ae, _ = sda.embed(1, pack_audio(noise_a).contiguous(), torch.bfloat16)
    x = torch.empty((S, HIDDEN), dtype=torch.bfloat16)
    x[ta:tb] = text_emb
    ci = 0
    for b, c in ref_vid_segs:
        x[b:c] = ref_vid_emb[ci:ci + (c - b)]; ci += c - b
    ci = 0
    for b, c in ref_aud_segs:
        x[b:c] = ref_aud_emb[ci:ci + (c - b)]; ci += c - b
    x[aa:ab] = ae
    x[va:vb] = ve
    # gold packed h and gold text_emb
    gold_packed = torch.from_numpy(np.fromfile(Gp + "packed_h.bf16", dtype=np.uint16)).view(torch.bfloat16).reshape(S, HIDDEN).float()
    gold_text = torch.from_numpy(np.fromfile(Gp + "text_emb.bf16", dtype=np.uint16)).view(torch.bfloat16).reshape(Ltext, HIDDEN).float()
    res = {"our_packed_vs_gold_packed_rel": rel(x.float(), gold_packed),
           "our_text_vs_gold_text_rel": rel(x[ta:tb].float(), gold_text)}
    print(json.dumps(res), flush=True)
    # gold velocity
    d = torch.load(Gp + "step0.pt", map_location="cpu", weights_only=False)
    nv_vals = 24 * lt * lat_h * lat_w
    gvel = (d["x_v"].float().reshape(-1)[:nv_vals] - d["out_v"].float().reshape(-1)[:nv_vals]).reshape(1, 24, lt, lat_h, lat_w)
    vr = list(range(va, vb)); ar = list(range(aa, ab))
    vr_np = np.ascontiguousarray(vr, dtype=np.int32); ar_np = np.ascontiguousarray(ar, dtype=np.int32)
    ms = (ctypes.c_double * 3)()

    def run_fp(xx):
        sda.upload(xx, seg_np, len(ut), tvals, cosf, sinf)
        vo = torch.empty((len(vr), 96), dtype=torch.float32)
        ao = torch.empty((len(ar), 32), dtype=torch.float32)
        rc = lib.p13b_forward_fp(h, vr_np.ctypes.data, len(vr), ar_np.ctypes.data, len(ar),
                                 vo.data_ptr(), ao.data_ptr(), ms)
        if rc != 0:
            raise RuntimeError("fp rc=%d %s" % (rc, sda.err()))
        raw = -unpatchify_video(vo, lt, lat_h // 2, lat_w // 2, 24)
        return rel(raw, gvel)

    # (a) our packed x
    xa = x.clone()
    res["fp_our_x_velocity_rel"] = run_fp(xa)
    print("[a] fp on our packed x:", res["fp_our_x_velocity_rel"], flush=True)
    # (b) our packed x with gold text rows
    xb = x.clone(); xb[ta:tb] = gold_text.to(torch.bfloat16)
    res["fp_our_x_goldtext_velocity_rel"] = run_fp(xb)
    print("[b] fp on our x + gold text:", res["fp_our_x_goldtext_velocity_rel"], flush=True)
    # (c) gold packed h
    xc = gold_packed.to(torch.bfloat16)
    res["fp_gold_packed_velocity_rel"] = run_fp(xc)
    print("[c] fp on gold packed h:", res["fp_gold_packed_velocity_rel"], flush=True)
    # (d) our packed x with ALL gold rows except video/audio (i.e. gold text+ref rows, our video rows)
    xd = gold_packed.to(torch.bfloat16).clone()
    xd[va:vb] = x[va:vb]; xd[aa:ab] = x[aa:ab]
    res["fp_gold_except_target_velocity_rel"] = run_fp(xd)
    print("[d] fp on gold packed (target rows from our noise):", res["fp_gold_except_target_velocity_rel"], flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
