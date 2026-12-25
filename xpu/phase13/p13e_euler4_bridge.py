#!/usr/bin/env python3
"""Phase-13e: euler4 Ref2VA parity with the fp block path + torch-SDPA attention bridge (per-layer split: pre -> torch SDPA bf16 -> post)
(xpu/phase13/p13b_dit.cpp), same prompt/refs/seed/sigmas as phase 9.

Steps:
  * embed packed x (text from our XPU text refiner or the torch bridge, ref
    rows, patch proj, noise rows)
  * 4-step euler with fp forward (p13b_forward_fp) -- the fp forward mutates the
    workspace x in place, so re-upload the packed x every step
  * compare the final latents with the gold final latents (samples/p9_ref2va/
    gold_ref/final_latents.pt) and, optional, decode with the ComfyUI VAEs and
    compare frames with the gold frames (samples/p9_ref2va/gold_ref/frames_uint8.npy)

Usage: p13c_euler4_test.py --lib ... --te-dir ... --refs-dir ... --gold-dir ...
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


def simple_scheduler_sigmas(steps, shift=SHIFT_V):
    ts = torch.arange(1, 1001, dtype=torch.float64) / 1000
    sig = L.time_snr_shift(shift, ts)
    ss = len(sig) / steps
    out = [float(sig[-(1 + int(x * ss))]) for x in range(steps)]
    out.append(0.0)
    return torch.tensor(out, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--gold-ref-dir", default=None, help="samples/p9_ref2va/gold_ref (final latents/frames)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--text-bridge", action="store_true", default=True)
    ap.add_argument("--no-bridge", action="store_true", help="use the in-C++ attention path (p13b_forward_fp)")
    ap.add_argument("--no-text-bridge", dest="text_bridge", action="store_false")
    ap.add_argument("--latents-out", default=None)
    ap.add_argument("--frames-out", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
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
    for nm, at_ in [("p13b_open", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]),
                    ("p13b_forward_fp", [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
                    ("p13b_layer_pre", [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]),
                    ("p13b_layer_post", [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]),
                    ("p13b_final_only", [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])]:
        f = getattr(lib, nm); f.argtypes = at_; f.restype = ctypes.c_int
    t0 = time.time()
    h = lib.p13b_open(CKPT.encode(), 50, 1)
    if h < 0:
        raise RuntimeError("p13b_open: " + sda.err())
    sda.h = h
    print("[e4] p13b_open %.1fs" % (time.time() - t0), flush=True)
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
    tc, ts = L.rope_cos_sin_text(Ltext, inv)
    tcos = tc.contiguous().numpy().astype(np.float32); tsin = ts.contiguous().numpy().astype(np.float32)
    sda.text_rope(tcos, tsin)
    # ---- static embeddings ----
    if a.text_bridge:
        from p13c_textrefiner_bridge import refine_text
        text_emb = refine_text(cond)
    else:
        text_emb, _ = sda.embed(2, cond, torch.bfloat16)
    seg_of = {k: (b, c) for b, c, k in layout.segments}
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    vid_parts, aud_parts = [], []
    for r in refs:
        if r.get("latent") is not None:
            rr = patchify_video(r["latent"]).float()
            g = torch.Generator("cpu").manual_seed(a.seed)
            noise = torch.randn(rr.shape, generator=g, dtype=torch.float32)
            vid_parts.append(VISUAL_COND_TIMESTEP * rr + (1.0 - VISUAL_COND_TIMESTEP) * noise)
        if r.get("audio_latent") is not None and int(r.get("ref_audio_t", 0)) > 0:
            aud_parts.append(pack_audio(r["audio_latent"]).float())
    ref_vid_emb, _ = sda.embed(0, torch.cat(vid_parts, dim=0).contiguous(), torch.bfloat16)
    ref_aud_emb, _ = sda.embed(1, torch.cat(aud_parts, dim=0).contiguous(), torch.bfloat16)
    ref_vid_segs = [(b, c) for b, c, k in layout.segments if k == "ref_img"]
    ref_aud_segs = [(b, c) for b, c, k in layout.segments if k == "ref_audio"]
    gen = torch.Generator("cpu").manual_seed(a.seed)
    noise_v = torch.randn((1, 24, lt, lat_h, lat_w), generator=gen, dtype=torch.float32)
    noise_a = torch.randn((1, 32, 2, at), generator=gen, dtype=torch.float32)
    x_v = noise_v.clone(); x_a = noise_a.clone()
    audio_scale = SHIFT_V / SHIFT_A

    def embed_packed(vid_lat, aud_lat):
        # phase-13d: target rows are bf16-valued f32 (vendor casts x to bf16)
        ve, _ = sda.embed(0, patchify_video(vid_lat).contiguous().to(torch.bfloat16).float(), torch.bfloat16)
        ae, _ = sda.embed(1, pack_audio(aud_lat).contiguous().to(torch.bfloat16).float(), torch.bfloat16)
        x = torch.empty((S, HIDDEN), dtype=torch.bfloat16)
        x[ta:tb] = text_emb
        ci = 0
        for b, c in ref_vid_segs:
            x[b:c] = ref_vid_emb[ci:ci + (c - b)]; ci += c - b
        ci = 0
        for b, c in ref_aud_segs:
            x[b:c] = ref_aud_emb[ci:ci + (c - b)]; ci += c - b
        x[aa:ab] = ae; x[va:vb] = ve
        return x

    sigmas = simple_scheduler_sigmas(a.steps)
    # M_FIXED = max unique t over steps (as p9_run)
    used_kinds = {k for _, _, k in layout.segments}
    M_FIXED = 2
    for si in range(len(sigmas) - 1):
        ts_ = max(float(sigmas[si]), 1e-6)
        tv_ = 1.0 - ts_; ta_ = 1.0 - L.time_shift_sigma(ts_, SHIFT_V, SHIFT_A)
        vals = {round(tv_, 6), round(ta_, 6)}
        if "cond" in used_kinds or "ref_img" in used_kinds:
            vals.add(round(max(tv_, VISUAL_COND_TIMESTEP), 6))
        if "cond_audio" in used_kinds or "ref_audio" in used_kinds:
            vals.add(round(max(ta_, AUDIO_COND_TIMESTEP), 6))
        M_FIXED = max(M_FIXED, len(vals))
    sda.reset(S, M_FIXED)
    vr = list(range(va, vb)); ar = list(range(aa, ab))
    vr_np = np.ascontiguousarray(vr, dtype=np.int32); ar_np = np.ascontiguousarray(ar, dtype=np.int32)
    vo = torch.empty((len(vr), 96), dtype=torch.float32); ao = torch.empty((len(ar), 32), dtype=torch.float32)
    ms = (ctypes.c_double * 3)()
    # ---- phase-13e torch-SDPA attention bridge buffers ----
    dev = None
    if not a.no_bridge:
        sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        INNER = 56 * 128
        qkv_t = torch.empty((S, 21504), dtype=torch.bfloat16, device=dev)
        qb = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
        kb = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
        vb2 = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
        attn_t = torch.empty((S, INNER), dtype=torch.bfloat16, device=dev)
        qsrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 0)
        ksrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 7168)
        vsrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 14336)
    timings = {"forward_ms": []}
    t_start = time.time()
    for i in range(len(sigmas) - 1):
        sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
        ts_ = max(sigma, 1e-6)
        sigma_a = L.time_shift_sigma(ts_, SHIFT_V, SHIFT_A)
        carry = sigma_a / ts_
        x_a_model_in = x_a * carry
        xpack = embed_packed(x_v, x_a_model_in)
        ut, segs = mod_segments_for(layout, ts_, text_tags=tags, M_FIXED=M_FIXED)
        seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
        tvals = torch.tensor(ut, dtype=torch.float32).numpy().astype(np.float32)
        sda.upload(xpack, seg_np, len(ut), tvals, cosf, sinf)
        if a.no_bridge:
            rc = lib.p13b_forward_fp(h, vr_np.ctypes.data, len(vr), ar_np.ctypes.data, len(ar),
                                     vo.data_ptr(), ao.data_ptr(), ms)
            if rc != 0:
                raise RuntimeError("fp rc=%d %s" % (rc, sda.err()))
            t_fwd = ms[0]
        else:
            t0b = time.time()
            with torch.no_grad():
                for Li in range(50):
                    ms1 = ctypes.c_double(0.0)
                    if lib.p13b_layer_pre(h, Li, ctypes.c_void_p(qkv_t.data_ptr()), ctypes.byref(ms1)) != 0:
                        raise RuntimeError("pre: " + sda.err())
                    qb.copy_(qsrc.transpose(0, 1).unsqueeze(0))
                    kb.copy_(ksrc.transpose(0, 1).unsqueeze(0))
                    vb2.copy_(vsrc.transpose(0, 1).unsqueeze(0))
                    o = torch.nn.functional.scaled_dot_product_attention(qb, kb, vb2)
                    attn_t.copy_(o.squeeze(0).transpose(0, 1).reshape(S, INNER))
                    if lib.p13b_layer_post(h, Li, ctypes.c_void_p(attn_t.data_ptr()), ctypes.byref(ms1)) != 0:
                        raise RuntimeError("post: " + sda.err())
            msf = (ctypes.c_double * 3)()
            rc = lib.p13b_final_only(h, vr_np.ctypes.data, len(vr), ar_np.ctypes.data, len(ar),
                                     vo.data_ptr(), ao.data_ptr(), msf)
            if rc != 0:
                raise RuntimeError("final: " + sda.err())
            t_fwd = (time.time() - t0b) * 1000.0
        timings["forward_ms"].append(t_fwd)
        raw_v = -unpatchify_video(vo, lt, lat_h // 2, lat_w // 2, 24)
        raw_a = -unpack_audio(ao)
        out_a = (1.0 - audio_scale) * (x_a * carry) + (1.0 + (audio_scale - 1.0) * sigma_a) * raw_a
        x_v = x_v + raw_v * (sigma_next - sigma)
        x_a = x_a + out_a * (sigma_next - sigma)
        print("[e4] step %d sigma %.5f -> %.5f  x_v rms %.4f x_a rms %.4f (%.0f ms)" % (
            i, sigma, sigma_next, float(x_v.pow(2).mean().sqrt()), float(x_a.pow(2).mean().sqrt()), t_fwd), flush=True)
    x_a_out = x_a / audio_scale
    timings["sampler_s"] = time.time() - t_start
    res = {"timings": timings}
    if a.latents_out:
        torch.save({"video_latent": x_v, "audio_latent": x_a_out}, a.latents_out)
    gd = a.gold_ref_dir
    if gd and os.path.exists(os.path.join(gd, "final_latents.pt")):
        g = torch.load(os.path.join(gd, "final_latents.pt"), map_location="cpu", weights_only=False)
        gv = g["video_latent"].float(); ga = g["audio_latent"].float()
        res["final_latent_video_relL2"] = rel(x_v, gv)
        res["final_latent_audio_relL2"] = rel(x_a_out, ga)
        res["final_latent_video_cos"] = float((x_v.double() * gv.double()).sum() / (x_v.double().norm() * gv.double().norm()))
        print("[e4] final latent video relL2 %.4e (cos %.6f)  audio relL2 %.4e" % (
            res["final_latent_video_relL2"], res["final_latent_video_cos"], res["final_latent_audio_relL2"]), flush=True)
        # decode frames with the ComfyUI VAEs (same as gold)
        if a.frames_out:
            sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
            import comfy.sd, comfy.utils
            import comfy.model_management as mm
            VIDEO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors"
            AUDIO_VAE = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"
            t0 = time.time()
            vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)
            vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)
            with torch.no_grad():
                frames = vvae.decode(x_v.to(device=mm.vae_device(), dtype=torch.float32))
            fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            if fr.ndim == 5:
                fr = fr[0]
            np.save(a.frames_out, fr.numpy())
            timings["video_decode_s"] = time.time() - t0
            print("[e4] video decode %.1fs" % timings["video_decode_s"], flush=True)
            if os.path.exists(os.path.join(gd, "frames_uint8.npy")):
                gf = np.load(os.path.join(gd, "frames_uint8.npy")).astype(np.float32)
                of = fr.numpy().astype(np.float32)
                res["frames_relL2"] = float(np.linalg.norm(of - gf) / np.linalg.norm(gf))
                res["frames_mean_abs_diff_255"] = float(np.abs(of - gf).mean())
                print("[e4] frames relL2 %.4e  mean abs diff %.2f/255" % (res["frames_relL2"], res["frames_mean_abs_diff_255"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
