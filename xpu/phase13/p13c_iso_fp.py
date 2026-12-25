#!/usr/bin/env python3
"""Phase-13c: isolated per-layer parity of the fp block body:
feed gold in_blk{L} -> our fp block L (P13B_LAYER_ONLY=L) -> compare with gold
after_blk{L}.  Reports relL2 for L in a list; also the layer-0 sub-op
attribution (prologue/attention/etc. if dumps available).
"""
import argparse
import ctypes
import json
import os
import sys
import tempfile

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
    ap.add_argument("--layers", default="0,1,2,3,5,10,20,30,35,40,45,49")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-dir", default=None, help="keep the dumps in this dir (no temp)")
    a = ap.parse_args()
    G = a.gold_dir if a.gold_dir.endswith("/") else a.gold_dir + "/"
    want = [int(t) for t in a.layers.split(",")]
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
    lib = P6Lib(a.lib)
    lib.lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.lib.p13b_open.restype = ctypes.c_int
    lib.lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.lib.p13b_forward_fp.restype = ctypes.c_int
    nl = max(want) + 1
    lib.h = lib.lib.p13b_open(CKPT.encode(), nl, 1)
    if lib.h < 0:
        raise RuntimeError("p13b_open: " + lib.err())
    lib.text_rope(tcos, tsin)
    lib.reset(S, len(ut))
    res = {}
    for Lidx in want:
        xin = rb(G + f"in_blk{Lidx}.bf16", (S, HIDDEN))
        lib.upload(xin, seg_np, len(ut), tvals, cosf, sinf)
        os.environ["P13B_LAYER_ONLY"] = str(Lidx)
        dd = a.dump_dir or tempfile.mkdtemp(prefix="p13c_iso_")
        os.makedirs(dd, exist_ok=True)
        os.environ["P13B_DUMP_DIR"] = dd
        ms = (ctypes.c_double * 3)()
        rc = lib.lib.p13b_forward_fp(lib.h, None, 0, None, 0, None, None, ms)
        if rc != 0:
            raise RuntimeError("fp rc=%d %s" % (rc, lib.err()))
        y = rb(os.path.join(dd, f"xp13b_layer_{Lidx}.bf16"), (S, HIDDEN))
        g = rb(G + f"after_blk{Lidx}.bf16", (S, HIDDEN))
        r = rel(y, g)
        res[Lidx] = {"relL2": r, "eq_frac": float((y == g).float().mean()),
                     "ms": ms[0]}
        print("[iso-fp] L%d: relL2 %.4e  eq %.4f  %.1f ms" % (Lidx, r, res[Lidx]["eq_frac"], ms[0]), flush=True)
        if not a.dump_dir:
            import shutil
            shutil.rmtree(dd, ignore_errors=True)
        del os.environ["P13B_LAYER_ONLY"]
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
