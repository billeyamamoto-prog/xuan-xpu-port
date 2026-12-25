#!/usr/bin/env python3
"""Phase-13 (local/any machine): compare our p6_stage_block dumps (blk0/xp_*)
against the gold dumps (gold_all/*): relL2 per stage + per-segment stats.

Usage: p13_cmp_blk0.py GOLD_DIR OUR_DIR
SPDX-License-Identifier: Apache-2.0
"""
import sys

import numpy as np
import torch

G = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p13/work/gold_all"
B = sys.argv[2] if len(sys.argv) > 2 else "/tmp/xuan-xpu-p13/work/blk0"
S, H = 11221, 5376


def rb(p, shape):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(shape).float()


def r32(p, shape):
    return torch.from_numpy(np.fromfile(p, dtype=np.float32)).reshape(shape)


def rel(a, b):
    a = a.double(); b = b.double()
    return float(((a - b).norm() / (b.norm() + 1e-30)).item())


segs = [("text", 0, 1231), ("ref_img1", 1231, 1615), ("ref_aud1", 1615, 1745), ("ref_img2", 1745, 6353),
        ("ref_aud2", 6353, 6483), ("audio", 6483, 6613), ("video", 6613, 11221)]

ours = {
    "attn": rb(B + "/xp_attn.bf16", (S, 7168)),
    "qkv_pre": rb(B + "/xp_qkv_pre_rope.bf16", (S, 21504)),
    "qkv_rope": rb(B + "/xp_qkv_rope.bf16", (S, 21504)),
    "delta1": rb(B + "/xp_delta1.bf16", (S, H)),
    "x1": rb(B + "/xp_x1.bf16", (S, H)),
    "fc1": rb(B + "/xp_fc1.bf16", (S, 28672)),
    "delta2": rb(B + "/xp_delta2.bf16", (S, H)),
    "x2": rb(B + "/xp_x2.bf16", (S, H)),
}
gold = {
    "attn_out_blk0": rb(G + "/attn_out_blk0.bf16", (S, H)),
    "after_blk0": rb(G + "/after_blk0.bf16", (S, H)),
    "attn_in_blk0": rb(G + "/attn_in_blk0.bf16", (S, H)),
    "qkv_blk0": rb(G + "/qkv_blk0.bf16", (S, 21504)),
    "oproj_out_blk0": r32(G + "/oproj_out_blk0.f32", (S, H)),
    "in_blk0": rb(G + "/in_blk0.bf16", (S, H)),
}
print("== ours vs gold: final layer state ==")
print(f"x2 ours vs after_blk0: relL2 {rel(ours['x2'], gold['after_blk0']):.4e}")
print(f"x1 ours vs gold x1 (after_blk0 - delta2? not dumped): x1 rms {ours['x1'].pow(2).mean().sqrt():.3f}")
print()
print("== per-stage stats (rms / absmax / finite) ==")
for k, v in ours.items():
    print(f"  ours {k:9s} rms {v.pow(2).mean().sqrt():10.3f} absmax {v.abs().max():10.4g} finite={bool(torch.isfinite(v).all())}")
for k, v in gold.items():
    print(f"  gold {k:15s} rms {v.pow(2).mean().sqrt():10.3f} absmax {v.abs().max():10.4g} finite={bool(torch.isfinite(v).all())}")
print()
print("== attention output (ours xp_attn [S,7168]) per segment ==")
for nm, a, b in segs:
    o = ours["attn"][a:b]; g = gold["attn_out_blk0"][a:b]
    print(f"  {nm:9s} ours rms {o.pow(2).mean().sqrt():9.3f} absmax {o.abs().max():8.2f} | gold rms {g.pow(2).mean().sqrt():9.3f} absmax {g.abs().max():8.2f}")
print()
print("== delta1 vs gold oproj_out (f32) ==")
print(f"  relL2 {rel(ours['delta1'], gold['oproj_out_blk0']):.4e}  (ours bf16 delta1 rms {ours['delta1'].pow(2).mean().sqrt():.3f}, gold oproj f32 rms {gold['oproj_out_blk0'].pow(2).mean().sqrt():.3f})")
for nm, a, b in segs:
    print(f"  {nm:9s} delta1 rms {ours['delta1'][a:b].pow(2).mean().sqrt():9.3f} | oproj f32 rms {gold['oproj_out_blk0'][a:b].pow(2).mean().sqrt():9.3f} | rel {rel(ours['delta1'][a:b], gold['oproj_out_blk0'][a:b]):.3e}")
print()
print("== qkv rope vs gold qkv_blk0 (gold qkv hook is pre-rope or post-rope? check both) ==")
print(f"  ours qkv_rope vs gold qkv_blk0: relL2 {rel(ours['qkv_rope'], gold['qkv_blk0']):.4e}")
print(f"  ours qkv_pre  vs gold qkv_blk0: relL2 {rel(ours['qkv_pre'], gold['qkv_blk0']):.4e}")
