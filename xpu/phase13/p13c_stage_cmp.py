#!/usr/bin/env python3
"""Phase-13c: compare the fp block stage dumps (xp13b_s{L}_*.bf16) against the
gold layer dumps (attn_in_blk{L}, qkv_blk0, oproj_out_blk0, after_blk{L},
mlp_in_blk{L}) for a given layer.

Reports relL2 of each stage (ours vs gold)."""
import sys

import numpy as np
import torch

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
import os
B = os.environ.get("P13_WORK", "/tmp/xuan-xpu-p13d/work")
D = sys.argv[2] if len(sys.argv) > 2 else B + "/fpstage/"
G = B + "/gold_all/"
A = B + "/adaln_gold/"
S, H = 11221, 5376


def rb(p, sh=None):
    a = torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16)
    return a.reshape(sh) if sh else a


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def r32(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.float32)).reshape(sh)


pairs = [
    ("prologue.bf16", G + f"attn_in_blk{L}.bf16", (S, H)),
    ("qkv.bf16", G + f"qkv_blk{L}.bf16" if L == 0 else None, (S, 21504)),
    ("delta1.bf16", G + f"oproj_out_blk{L}.f32" if L == 0 else None, (S, H)),
    ("x2.bf16", G + f"after_blk{L}.bf16", (S, H)),
    ("prologue2.bf16", G + f"mlp_in_blk{L}.bf16", (S, H)),
]
for nm, gp, sh in pairs:
    if gp is None or not __import__("os").path.exists(gp):
        print("%-18s (no gold ref)" % nm); continue
    o = rb(D + f"xp13b_s{L}_{nm}", sh)
    if gp.endswith(".f32"):
        g = r32(gp, sh)
    else:
        g = rb(gp, sh)
    print("%-18s vs %-24s rel %.4e  eq %.4f" % (nm, gp.split("/")[-1], rel(o, g), float((o == g.to(torch.bfloat16)).float().mean())))
for nm in ["attn.bf16", "qkv_rope.bf16", "x1.bf16", "fc1.bf16", "swiglu.bf16", "delta2.bf16"]:
    o = rb(D + f"xp13b_s{L}_{nm}")
    print("%-18s rms %.4f" % (nm, float(o.float().pow(2).mean().sqrt())))
