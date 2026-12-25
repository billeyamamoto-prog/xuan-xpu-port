#!/usr/bin/env python3
"""Phase-13e: torch-SDPA attention bridge for the Ref2VA fp block path.

Instead of our own attention kernel we split each fp block into
  pre-attention  (p13b_layer_pre: adaln -> norm1+mod -> qkv GEMM -> qk-norm+rope)
  attention      (torch.nn.functional.scaled_dot_product_attention bf16 - the
                  vendor's exact attention operator on the XPU, 33 ms at S=11221)
  post-attention (p13b_layer_post: out_proj GEMM -> gated residual ->
                  norm2+mod -> fc1 -> swiglu -> fc2 -> gated residual)
and drive the 50 layers from python.  The qkv / attention tensors are exchanged
through device USM pointers (torch xpu tensors) with SYCL device memcpy.

Reports: step0 velocity vs gold, per-stage timings (pre/sdpa/post/copies) and
peak VRAM (torch.xpu.max_memory_allocated + the lib's own USM is not tracked by
torch - noted).

Usage: p13e_bridge_test.py --lib ... --te-dir ... --refs-dir ... --gold-dir ...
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
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase6"))
from p13_run_helpers import (P6Lib, mod_segments_for, patchify_video, pack_audio,  # noqa: E402
                             unpatchify_video, HIDDEN, SHIFT_V, SHIFT_A,
                             VISUAL_COND_TIMESTEP)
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
    ap.add_argument("--text-bridge", action="store_true", default=True)
    ap.add_argument("--no-text-bridge", dest="text_bridge", action="store_false")
    ap.add_argument("--out", default=None)
    ap.add_argument("--layers-out", default=None)
    ap.add_argument("--dump-layers", default=None,
                    help="dir: dump per-layer hidden after each block (for layer relL2)")
    a = ap.parse_args()

    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    import comfy.model_management as mm
    dev = mm.get_torch_device()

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
    lib.p13b_layer_pre.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_layer_pre.restype = ctypes.c_int
    lib.p13b_layer_post.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_layer_post.restype = ctypes.c_int
    lib.p13b_final_only.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_final_only.restype = ctypes.c_int
    t_open = time.time()
    h = lib.p13b_open(CKPT.encode(), a.layers, 1)
    if h < 0:
        raise RuntimeError("p13b_open: " + sda.err())
    sda.h = h
    print("[br] p13b_open %.1fs" % (time.time() - t_open), flush=True)
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
    tc, ts = L.rope_cos_sin_text(Ltext, inv)
    tcos = tc.contiguous().numpy().astype(np.float32); tsin = ts.contiguous().numpy().astype(np.float32)
    sda.text_rope(tcos, tsin)
    ut, segs = mod_segments_for(layout, 1.0, text_tags=tags, M_FIXED=None)
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    tvals = torch.tensor(ut, dtype=torch.float32).numpy().astype(np.float32)
    sda.reset(S, len(ut))
    # text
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
    sda.upload(x, seg_np, len(ut), tvals, cosf, sinf)
    # gold velocity
    d = torch.load(Gp + "step0.pt", map_location="cpu", weights_only=False)
    nv_vals = 24 * lt * lat_h * lat_w
    gvel = (d["x_v"].float().reshape(-1)[:nv_vals] - d["out_v"].float().reshape(-1)[:nv_vals]).reshape(1, 24, lt, lat_h, lat_w)

    # bridge buffers (torch xpu tensors)
    qkv_t = torch.empty((S, 21504), dtype=torch.bfloat16, device=dev)
    q = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
    k = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
    v = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
    INNER = 56 * 128
    attn_t = torch.empty((S, INNER), dtype=torch.bfloat16, device=dev)
    qptr = qkv_t.data_ptr()
    # views for extracting q/k/v from qkv_t (as_strided [S,56,128] with row stride 21504)
    qsrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 0)
    ksrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 7168)
    vsrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 14336)

    timings = {"pre_ms": [], "sdpa_ms": [], "pack_ms": [], "unpack_ms": [], "post_ms": []}

    def run_all():
        for Li in range(a.layers):
            ms = ctypes.c_double(0.0)
            if lib.p13b_layer_pre(h, Li, ctypes.c_void_p(qptr), ctypes.byref(ms)) != 0:
                raise RuntimeError("pre: " + sda.err())
            timings["pre_ms"].append(ms.value)
            t0 = time.time()
            with torch.no_grad():
                q.copy_(qsrc.transpose(0, 1).unsqueeze(0))
                k.copy_(ksrc.transpose(0, 1).unsqueeze(0))
                v.copy_(vsrc.transpose(0, 1).unsqueeze(0))
                timings["pack_ms"].append((time.time() - t0) * 1000)
                t0 = time.time()
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                torch.xpu.synchronize()
                timings["sdpa_ms"].append((time.time() - t0) * 1000)
                t0 = time.time()
                attn_t.copy_(o.squeeze(0).transpose(0, 1).reshape(S, INNER))
                timings["unpack_ms"].append((time.time() - t0) * 1000)
            ms2 = ctypes.c_double(0.0)
            if lib.p13b_layer_post(h, Li, ctypes.c_void_p(attn_t.data_ptr()), ctypes.byref(ms2)) != 0:
                raise RuntimeError("post: " + sda.err())
            timings["post_ms"].append(ms2.value)
        vr = np.ascontiguousarray(np.arange(va, vb), dtype=np.int32)
        ar = np.ascontiguousarray(np.arange(aa, ab), dtype=np.int32)
        vo = torch.empty((len(vr), 96), dtype=torch.float32)
        ao = torch.empty((len(ar), 32), dtype=torch.float32)
        msf = (ctypes.c_double * 3)()
        rc = lib.p13b_final_only(h, vr.ctypes.data, len(vr), ar.ctypes.data, len(ar),
                                 vo.data_ptr(), ao.data_ptr(), msf)
        if rc != 0:
            raise RuntimeError("final: " + sda.err())
        timings["final_ms"] = msf[0]
        return vo, ao

    t0 = time.time()
    vo, ao = run_all()
    wall = time.time() - t0
    raw = -unpatchify_video(vo, lt, lat_h // 2, lat_w // 2, 24)
    res = {"wall_s": wall}
    res["velocity_video_relL2"] = rel(raw, gvel)
    res["velocity_video_cos"] = float((raw.float().double() * gvel.double()).sum() / (raw.float().double().norm() * gvel.double().norm()))
    res["timings_ms"] = {k_: (sum(v_) if isinstance(v_, list) else v_) for k_, v_ in timings.items()}
    res["timings_ms_per_layer"] = {
        "pre": float(np.mean(timings["pre_ms"])), "pack": float(np.mean(timings["pack_ms"])),
        "sdpa": float(np.mean(timings["sdpa_ms"])), "unpack": float(np.mean(timings["unpack_ms"])),
        "post": float(np.mean(timings["post_ms"]))}
    res["torch_xpu_max_alloc_gb"] = torch.xpu.max_memory_allocated() / 1e9
    print("[br] velocity video relL2 %.4e cos %.6f" % (res["velocity_video_relL2"], res["velocity_video_cos"]), flush=True)
    print("[br] wall %.2f s; per-layer ms: pre %.1f pack %.1f sdpa %.1f unpack %.1f post %.1f final %.1f" % (
        wall, res["timings_ms_per_layer"]["pre"], res["timings_ms_per_layer"]["pack"],
        res["timings_ms_per_layer"]["sdpa"], res["timings_ms_per_layer"]["unpack"],
        res["timings_ms_per_layer"]["post"], timings["final_ms"]), flush=True)
    print("[br] torch xpu max alloc %.2f GB" % res["torch_xpu_max_alloc_gb"], flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
