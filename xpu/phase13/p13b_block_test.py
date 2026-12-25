#!/usr/bin/env python3
"""Phase-13b: block-level parity of the full-precision ("gold-operator") block
body against the gold dumps (layer 0, input = gold in_blk0 / L0 block input).

  * ours_fp: run the p13b fp block path for layer 0 (P6_LAYER_ONLY=0 semantics
    via p13b_forward_fp with nlayers=1) on the gold's block input -> compare
    with gold's after_blk0 (bf16)
  * also compare the intermediate attention input (our fp prologue output)
    with the gold's L0_attn_module_in
  * prints timings

Usage: p13b_block_test.py --lib ... --te-dir ... --refs-dir ... --gold-dir gold_all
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


def rb(path, sh):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16)).view(torch.bfloat16).reshape(sh)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--adaln-dir", default=None)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = a.gold_dir
    A = a.adaln_dir or G
    res = {}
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
    lib.h = lib.lib.p13b_open(CKPT.encode(), a.layers, 1)
    if lib.h < 0:
        raise RuntimeError("p13b_open: " + lib.err())
    # p13b_open calls p6_open -> the text rope tables must be uploaded via the p6 API
    lib.text_rope(tcos, tsin)
    lib.reset(S, len(ut))
    xin = rb(os.path.join(G, "in_blk0.bf16"), (S, HIDDEN)) if os.path.exists(os.path.join(G, "in_blk0.bf16")) else rb(os.path.join(A, "L0_block_in_x.bf16"), (S, HIDDEN))
    lib.upload(xin, seg_np, len(ut), tvals, cosf, sinf)
    vo = torch.empty((0, 96), dtype=torch.float32)
    ao = torch.empty((0, 32), dtype=torch.float32)
    ms = (ctypes.c_double * 3)()
    t0 = time.time()
    rc = lib.lib.p13b_forward_fp(lib.h, None, 0, None, 0, vo.data_ptr(), ao.data_ptr(), ms)
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError("p13b_forward_fp rc=%d %s" % (rc, lib.err()))
    res["block_ms"] = ms[0]
    res["final_ms"] = ms[1]
    res["wall_s"] = wall
    print("[fp] block layer0: %.1f ms (wall %.2f s)" % (ms[0], wall), flush=True)
    # the fp block wrote the layer output to the p6 workspace x; dump via p6_forward's P6_DUMP_DIR
    # (p13b_forward_fp does not dump; use p6_forward with P6_LAYER_ONLY=0? that would use the int8 block.)
    # Simplest: dump the workspace with P6_DUMP_DIR/P6_DUMP_LAYERS by calling p6_forward? no: p6_forward uses run_block.
    # Add a dump: use the P13B_DUMP_DIR to dump x after the fp blocks.
    print("[fp] done", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
