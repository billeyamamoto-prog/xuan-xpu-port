#!/usr/bin/env python3
"""Phase-13b: step0 (sigma=1) velocity parity for the full-precision (fp) block
path, full pipeline: embed the packed input with the p6 embed path (text
refiner, ref rows, audio/video patch proj) exactly like p9_run, run the 50 fp
layers, final layer, then compare the video velocity with the gold's
model_output (x - denoised at sigma=1, gold step0.pt).

One process, ONE handle: p13b_open returns the p13b handle index which is the
same as the p6 handle index (p13b_open calls p6_open internally), so the p6
functions (p6_embed_batch/p6_upload/p6_text_rope/p6_reset) can be used on the
same handle.  The phase-9 int8 path is run afterwards with the same packed x
via p6_forward on the same handle, for a side-by-side number.

Usage: p13b_step0_test.py --lib ... --te-dir ... --refs-dir ... --gold-dir gold_all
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
                             unpatchify_video, unpack_audio, HIDDEN, SHIFT_V, SHIFT_A,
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
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-fp", action="store_true")
    ap.add_argument("--text-bridge", action="store_true",
                    help="phase-13c: compute the text rows with the torch reference/bridge "
                         "(p13c_textrefiner_bridge.refine_text) instead of our XPU refiner")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--dump-packed", default=None, help="write the packed x bf16 to this file")
    a = ap.parse_args()
    Gp = a.gold_dir if a.gold_dir.endswith("/") else a.gold_dir + "/"
    Ltext = int(json.load(open(os.path.join(a.te_dir, "cond_meta.json")))["L"])
    tags = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    cond = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(Ltext, 5120)
    refs = torch.load(os.path.join(a.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
    frame_count, lt, at = L.temporal_shape(a.frames)
    lat_h, lat_w = a.height // 16, a.width // 16
    layout = L.PackedLayout(Ltext, lt, lat_h, lat_w, at, refs=refs)
    S = layout.seq_len
    sda = P6Lib(a.lib)
    lib = sda.lib
    lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.p13b_open.restype = ctypes.c_int
    lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_forward_fp.restype = ctypes.c_int
    t0 = time.time()
    h = lib.p13b_open(CKPT.encode(), a.layers, 1)
    if h < 0:
        raise RuntimeError("p13b_open: " + sda.err())
    sda.h = h
    print("[s0] p13b_open %.1fs" % (time.time() - t0), flush=True)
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
    # ---- embed the packed input (same as p9_run): text refiner + ref rows + patch proj ----
    if a.text_bridge:
        sys.path.insert(0, HERE)
        from p13c_textrefiner_bridge import refine_text
        text_emb = refine_text(cond)
        print("[s0] text_emb from torch reference bridge: rms %.4f" % float(text_emb.float().pow(2).mean().sqrt()), flush=True)
    else:
        text_emb, _ = sda.embed(2, cond, torch.bfloat16)
    vid_parts, aud_parts = [], []
    for r in refs:
        if r.get("latent") is not None:
            rr = patchify_video(r["latent"]).float()
            g = torch.Generator("cpu").manual_seed(a.seed)
            noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
            rr = VISUAL_COND_TIMESTEP * rr + (1.0 - VISUAL_COND_TIMESTEP) * noise
            vid_parts.append(rr)
        if r.get("audio_latent") is not None and int(r.get("ref_audio_t", 0)) > 0:
            aud_parts.append(pack_audio(r["audio_latent"]).float())
    ref_vid_emb, _ = sda.embed(0, torch.cat(vid_parts, dim=0).contiguous(), torch.bfloat16)
    ref_aud_emb, _ = sda.embed(1, torch.cat(aud_parts, dim=0).contiguous(), torch.bfloat16)
    seg_of = {k: (b, c) for b, c, k in layout.segments}
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    ref_vid_segs = [(b, c) for b, c, k in layout.segments if k == "ref_img"]
    ref_aud_segs = [(b, c) for b, c, k in layout.segments if k == "ref_audio"]
    gen = torch.Generator("cpu").manual_seed(a.seed)
    noise_v = torch.randn((1, 24, lt, lat_h, lat_w), generator=gen, dtype=torch.float32)
    noise_a = torch.randn((1, 32, 2, at), generator=gen, dtype=torch.float32)
    # phase-13d: the vendor model casts the sampler x to bf16 at the model
    # boundary, so the target patch-proj rows are bf16-valued f32 inputs.
    vrows = patchify_video(noise_v).contiguous().numpy()
    arows = pack_audio(noise_a).contiguous().numpy()
    ve, _ = sda.embed(0, torch.from_numpy(vrows).to(torch.bfloat16).float(), torch.bfloat16)
    ae, _ = sda.embed(1, torch.from_numpy(arows).to(torch.bfloat16).float(), torch.bfloat16)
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
    print("[s0] packed x built; rms %.4f" % float(x.float().pow(2).mean().sqrt()), flush=True)
    if a.dump_packed:
        x.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tofile(a.dump_packed)
    sda.upload(x, seg_np, len(ut), tvals, cosf, sinf)
    vr = list(range(va, vb)); ar = list(range(aa, ab))
    res = {"S": S, "layers": a.layers}
    # ---- gold reference: model_output at sigma=1 = x - denoised ----
    import torch as T
    d = T.load(Gp + "step0.pt", map_location="cpu", weights_only=False)
    # the gold step0.pt x_v is the flat nested sampler variable: video latent
    # [1,24,12,48,32] in C order (442368 = 4608*96 values) followed by the audio
    # latent [1,32,2,65] (4160 = 130*32).  The model output is the velocity in the
    # same flat form; model_output = x - denoised (sigma=1).
    nv_vals = 24 * lt * lat_h * lat_w
    gx_all = d["x_v"].float().reshape(-1)
    gout_all = d["out_v"].float().reshape(-1)
    gvel_lat = (gx_all[:nv_vals] - gout_all[:nv_vals]).reshape(1, 24, lt, lat_h, lat_w)
    gvel_path = gvel_lat.reshape(-1, 96)  # will be compared in latent space below
    gvel = gvel_lat
    res["gold_velocity_video_rms"] = float(gvel.pow(2).mean().sqrt())
    # sanity: our noise_v (the sampler variable at sigma=1) should equal the gold's x_v slice
    res["sanity_noise_v_vs_gold_x"] = rel(noise_v.reshape(-1), gx_all[:nv_vals])
    # OLD int8 path on the same packed x and the same handle
    if not a.skip_int8:
        t0 = time.time()
        vo_i, ao_i, mblk_i, mfin_i = sda.forward(vr, ar)
        res["int8_block_ms"] = mblk_i; res["int8_final_ms"] = mfin_i; res["int8_wall_s"] = time.time() - t0
        raw_v_i = -unpatchify_video(vo_i, lt, lat_h // 2, lat_w // 2, 24)  # -> [1,24,T,H,W]
        res["int8_velocity_video_rel"] = rel(raw_v_i, gvel)
        print("[s0] int8 velocity video rel %.4e  (block %.1f ms)" % (res["int8_velocity_video_rel"], mblk_i), flush=True)
    # ---- fp path ----
    if not a.skip_fp:
        vo = torch.empty((len(vr), 96), dtype=torch.float32)
        ao = torch.empty((len(ar), 32), dtype=torch.float32)
        ms = (ctypes.c_double * 3)()
        t0 = time.time()
        vr_np = np.ascontiguousarray(vr, dtype=np.int32)
        ar_np = np.ascontiguousarray(ar, dtype=np.int32)
        rc = lib.p13b_forward_fp(h, vr_np.ctypes.data, len(vr), ar_np.ctypes.data, len(ar),
                                 vo.data_ptr(), ao.data_ptr(), ms)
        if rc != 0:
            raise RuntimeError("p13b_forward_fp rc=%d %s" % (rc, sda.err()))
        res["fp_block_ms"] = ms[0]; res["fp_final_ms"] = ms[1]; res["fp_wall_s"] = time.time() - t0
        raw_v_f = -unpatchify_video(vo, lt, lat_h // 2, lat_w // 2, 24)
        res["fp_velocity_video_rel"] = rel(raw_v_f, gvel)
        res["fp_velocity_video_cos"] = float((raw_v_f.double() * gvel.double()).sum() / (raw_v_f.double().norm() * gvel.double().norm()))
        print("[s0] fp   velocity video rel %.4e  cos %.6f  (block %.1f ms, final %.1f ms)" % (
            res["fp_velocity_video_rel"], res["fp_velocity_video_cos"], ms[0], ms[1]), flush=True)
        res["fp_velocity_video_rms"] = float(raw_v_f.pow(2).mean().sqrt())
        # audio: gold out_a is None in step0.pt; cannot compare -> skip
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
