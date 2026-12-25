#!/usr/bin/env python3
"""Phase-13e: isolated per-layer parity with the torch-SDPA attention bridge:
feed gold in_blk{L} -> p13b_layer_pre(L) -> torch SDPA bf16 -> p13b_layer_post(L)
-> compare with gold after_blk{L}.  Also optional: measure the attention branch
only (delta1 vs gold attn_out_blk{L}) by checking after pre+sdpa+... hmm we
compare the full block output here.

Usage: p13e_iso_bridge.py --lib ... --te-dir ... --refs-dir ... --gold-dir ...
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
from p13_run_helpers import P6Lib, mod_segments_for, HIDDEN  # noqa: E402
import p6_layout as L  # noqa: E402

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--layers", default="0,10,49")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    G = a.gold_dir if a.gold_dir.endswith("/") else a.gold_dir + "/"
    Ltext = int(json.load(open(os.path.join(a.te_dir, "cond_meta.json")))["L"])
    tags = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "text_tags.i32"), dtype=np.int32)).to(torch.int64)
    refs = torch.load(os.path.join(a.refs_dir, "ref_blocks.pt"), map_location="cpu", weights_only=False)
    _, lt, at = L.temporal_shape(39)
    layout = L.PackedLayout(Ltext, lt, 48, 32, at, refs=refs)
    S = layout.seq_len
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
    tc, ts = L.rope_cos_sin_text(Ltext, inv)
    tcos = tc.contiguous().numpy().astype(np.float32); tsin = ts.contiguous().numpy().astype(np.float32)
    ut, segs = mod_segments_for(layout, 1.0, text_tags=tags, M_FIXED=None)
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    tvals = torch.tensor(ut, dtype=torch.float32).numpy().astype(np.float32)
    sda = P6Lib(a.lib)
    lib = sda.lib
    lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.p13b_open.restype = ctypes.c_int
    lib.p13b_layer_pre.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_layer_pre.restype = ctypes.c_int
    lib.p13b_layer_post.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.p13b_layer_post.restype = ctypes.c_int
    lib.p13b_get_x.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.p13b_get_x.restype = ctypes.c_int
    want = [int(v) for v in a.layers.split(",")]
    h = lib.p13b_open(CKPT.encode(), max(want) + 1, 1)
    if h < 0:
        raise RuntimeError("p13b_open: " + sda.err())
    sda.h = h
    sda.text_rope(tcos, tsin)
    sda.reset(S, len(ut))
    INNER = 56 * 128
    qkv_t = torch.empty((S, 21504), dtype=torch.bfloat16, device=dev)
    q = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
    k = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
    v = torch.empty((1, 56, S, 128), dtype=torch.bfloat16, device=dev)
    attn_t = torch.empty((S, INNER), dtype=torch.bfloat16, device=dev)
    qsrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 0)
    ksrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 7168)
    vsrc = torch.as_strided(qkv_t, (S, 56, 128), (21504, 128, 1), 14336)
    res = {}
    for Li in want:
        xin = rb(G + f"in_blk{Li}.bf16", (S, HIDDEN))
        sda.upload(xin, seg_np, len(ut), tvals, cosf, sinf)
        ms = ctypes.c_double(0.0)
        if lib.p13b_layer_pre(h, Li, ctypes.c_void_p(qkv_t.data_ptr()), ctypes.byref(ms)) != 0:
            raise RuntimeError("pre: " + sda.err())
        tpre = ms.value
        with torch.no_grad():
            q.copy_(qsrc.transpose(0, 1).unsqueeze(0))
            k.copy_(ksrc.transpose(0, 1).unsqueeze(0))
            v.copy_(vsrc.transpose(0, 1).unsqueeze(0))
            t0 = time.time()
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            torch.xpu.synchronize()
            tsd = (time.time() - t0) * 1000
            attn_t.copy_(o.squeeze(0).transpose(0, 1).reshape(S, INNER))
        if lib.p13b_layer_post(h, Li, ctypes.c_void_p(attn_t.data_ptr()), ctypes.byref(ms)) != 0:
            raise RuntimeError("post: " + sda.err())
        xout = np.empty((S, HIDDEN), dtype=np.uint16)
        lib.p13b_get_x(h, xout.ctypes.data)
        y = torch.from_numpy(xout).view(torch.bfloat16).reshape(S, HIDDEN)
        g = rb(G + f"after_blk{Li}.bf16", (S, HIDDEN))
        r = rel(y, g)
        res[Li] = {"relL2": r, "eq_frac": float((y == g).float().mean()), "pre_ms": tpre, "sdpa_ms": tsd, "post_ms": ms.value}
        print("[iso-bridge] L%d: relL2 %.4e  eq %.4f  pre %.1f sdpa %.1f post %.1f ms" % (
            Li, r, res[Li]["eq_frac"], tpre, tsd, ms.value), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
