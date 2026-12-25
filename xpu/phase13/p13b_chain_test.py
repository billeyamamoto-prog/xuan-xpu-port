#!/usr/bin/env python3
"""Phase-13b: chain test of the full-precision (dequantised-bf16 GEMM) block
body over the gold packed_h (50 layers), layer-by-layer dumps and final-layer
velocity vs gold.

Same scenario as phase 13's chain test; the only difference is the block body
(p13b fp: dequant + un-rotate weights -> bf16 GEMM + bf16 prologue/SwiGLU).

Usage: p13b_chain_test.py --lib ... --te-dir ... --refs-dir ... --gold-dir gold_all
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
    ap.add_argument("--layers", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = a.gold_dir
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
    cosf = cs[0].contiguous().numpy().astype(np.float32)
    sinf = cs[1].contiguous().numpy().astype(np.float32)
    tc, ts = L.rope_cos_sin_text(Ltext, inv)
    tcos = tc.contiguous().numpy().astype(np.float32)
    tsin = ts.contiguous().numpy().astype(np.float32)
    ut, segs = mod_segments_for(layout, 1.0, text_tags=tags, M_FIXED=None)
    seg_np = np.asarray([v for s in segs for v in s], dtype=np.int32)
    tvals = torch.tensor(ut, dtype=torch.float32).numpy().astype(np.float32)
    lib = P6Lib(a.lib)
    lib.lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.lib.p13b_open.restype = ctypes.c_int
    lib.lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.lib.p13b_forward_fp.restype = ctypes.c_int
    t0 = time.time()
    lib.h = lib.lib.p13b_open(CKPT.encode(), a.layers, 1)
    if lib.h < 0:
        raise RuntimeError("p13b_open: " + lib.err())
    print("[fp] lib opened in %.1fs" % (time.time() - t0), flush=True)
    lib.text_rope(tcos, tsin)
    lib.reset(S, len(ut))
    packed = rb(os.path.join(G, "packed_h.bf16"), (S, HIDDEN))
    lib.upload(packed, seg_np, len(ut), tvals, cosf, sinf)
    dd = os.environ.get("P13B_CHAIN_DIR", "/tmp/xuan-xpu-p13c/work/fpchain")
    os.makedirs(dd, exist_ok=True)
    os.environ["P13B_DUMP_DIR"] = dd
    vr = list(range(6613, 11221))
    ar = list(range(6483, 6613))
    vr_np = np.ascontiguousarray(vr, dtype=np.int32)
    ar_np = np.ascontiguousarray(ar, dtype=np.int32)
    vo = torch.empty((len(vr), 96), dtype=torch.float32)
    ao = torch.empty((len(ar), 32), dtype=torch.float32)
    ms = (ctypes.c_double * 3)()
    t0 = time.time()
    rc = lib.lib.p13b_forward_fp(lib.h, vr_np.ctypes.data, len(vr), ar_np.ctypes.data, len(ar),
                                 vo.data_ptr(), ao.data_ptr(), ms)
    if rc != 0:
        raise RuntimeError("p13b_forward_fp rc=%d %s" % (rc, lib.err()))
    print("[fp] chain: block %.1f ms final %.1f ms  wall %.2f s" % (ms[0], ms[1], time.time() - t0), flush=True)
    res = {"block_ms": ms[0], "final_ms": ms[1]}
    y = rb(os.path.join(dd, f"xp13b_layer_{a.layers - 1}.bf16"), (S, HIDDEN)).float()
    g = rb(os.path.join(G, f"after_blk{a.layers - 1}.bf16"), (S, HIDDEN)).float()
    res["chain_final_rel"] = rel(y, g)
    print("[fp] chain final hidden vs gold after_blk49: rel %.4e  rms ours %.1f gold %.1f" % (
        res["chain_final_rel"], float(y.pow(2).mean().sqrt()), float(g.pow(2).mean().sqrt())), flush=True)
    gv = torch.from_numpy(np.fromfile(os.path.join(G, "final_out_video.f32"), dtype=np.float32)).reshape(-1, 96)
    ga = torch.from_numpy(np.fromfile(os.path.join(G, "final_out_audio.f32"), dtype=np.float32)).reshape(-1, 32)
    res["velocity_video_rel"] = rel(vo, gv)
    res["velocity_audio_rel"] = rel(ao, ga)
    print("[fp] velocity video rel %.4e  audio rel %.4e   (int8 path: 0.11863 / 0.03392)" % (
        res["velocity_video_rel"], res["velocity_audio_rel"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
